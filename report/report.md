# Coastal Erosion & Mangroves Health Satellite Tracker (IOMP 203)

**Project Code:** IOMP 203 (SDG 14 — Life Below Water, Target 14.2; secondary: SDG 13, SDG 15)  
**Technology Readiness Level:** TRL-3 (Proof of Concept)  
**Study Site:** Coringa Wildlife Sanctuary & Godavari River Delta, Andhra Pradesh, India (`2018–2025`)  
**Coordinate Reference System:** `EPSG:32644` (WGS 84 / UTM Zone 44N, `10 m` spatial grid)  
**Template Mapping:** *TODO — pending college report template and citation style confirmation from faculty (`report/outline.md`).*

---

## 1. Abstract

Deltaic mangrove shorelines along India's east coast experience coupled pressures from wave-driven erosion, upstream sediment retention, cyclone impacts, and aquaculture expansion, creating a need for low-cost, repeatable monitoring between sparse field surveys. This proof-of-concept study (IOMP 203, TRL-3) evaluates annual shoreline migration and mangrove dynamics across the Coringa Wildlife Sanctuary and Godavari River delta (`82.15°E–82.40°E, 16.50°N–17.02°N`) from `2018` to `2025` using `10 m` dry-season (`Jan–Apr`) Sentinel-2 L2A and Sentinel-1 C-band synthetic aperture radar (`VV`/`VH`) imagery within a Google Earth Engine–compatible Python workflow. Spectral indices (`NDVI`, `NDWI`, `MNDWI`) drive a pooled Otsu water mask (`t* = 0.081790`), automated contour shoreline extraction, `1,236` DSAS-style shore-normal transects (`100 m` spacing), `6 km` coastal-strip mangrove accounting, and per-patch `NDVI` health tracking. Across `1,214` valid transects, `75.62%` eroded (overall median Linear Regression Rate `-9.030 m yr⁻¹`, mean `-13.097 m yr⁻¹`, or `-9.96 m yr⁻¹` excluding `63` flagged outlier transects), led by outer Hope Island spit rollover (`-36.395 m yr⁻¹` outer retreat vs. `+12.114 m yr⁻¹` bayward advance). Baseline mangrove extent rose from `28,404.73 ha` (`2018`) to `29,155.78 ha` (`2025`, `+751.05 ha`), tracking `GMW v4.1.12` (`18,902.18 → 19,905.82 ha`) while over-predicting inland vegetation (`IoU = 0.5677, F1 = 0.7242` in `2025`). A 7-band `smp.Unet` (`ResNet-34`, `DiceLoss`, `2018–2024` train, `2025` held out) eliminated this over-prediction, lifting held-out `2025` mangrove `IoU` to **`0.9483` (`F1 = 0.9735`, `20,351.25 ha`)**, semi-independent (`GMW`-family) `GMW v4.0` 958-point accuracy from `0.8674` to **`0.9749`**, and `1 km`-corridor shoreline MAE vs. OSM from `269.78 m` to `237.67 m`. **Interpretation caveats:** (i) the U-Net is trained on `GMW` labels (`2018–2024`) and scored against `GMW` `2025` over the same footprint, so its `IoU` measures label reproduction on a held-out year, not independent mapping accuracy (a persistence baseline carrying `GMW 2024` forward scores `IoU = 0.9940` on the same valid mask, and `0.9929` vs. `0.9072` spatial-holdout U-Net and `0.9321` same-block temporal U-Net on a held-out spatial block, while the `GMW v4.0` points are from the same product family); (ii) the spectral baseline over-predicts mangrove (`29,155.78 ha` vs. `19,905.82 ha` GMW and `20,869.86 ha` WorldCover), so the `+751.05 ha` baseline gain and the NDVI shift are baseline-mask artefacts, and the `GMW`/U-Net areas are preferred; (iii) the static, undated OSM line cannot validate the shoreline rates either way (offset `~190–290 m`), and the tidal waterline shift is up to `~77 m` on `≤1°` flats (worst case; `~15–20 m` is the general noise floor), so rates are indicative until hand-digitised reference shorelines exist. Results are also limited by `10 m` creek-edge mixing, `~1.85 m` tidal variation (`~15–20 m` positional noise floor), and `~30 m` GMW label smoothing, and are delivered via an interactive Streamlit + Folium + Plotly dashboard.

---

## 2. Introduction

### 2.1 Coastal Erosion and SDG 14 Context

Low-lying river deltas sit at the interface of marine wave energy, tidal currents, and fluvial sediment delivery, making their shorelines highly sensitive to anthropogenic and climatic forcing. Along the `1,027.58 km` coastline of Andhra Pradesh, India, the National Centre for Coastal Research (NCCR) documented `31.95%` of the coast undergoing erosion (`1990–2022`), rising from `28.7%` in the earlier `1990–2018` assessment [19, 20]. Within the Godavari delta region, Kakinada district recorded `52.99%` erosion across `119.26 km` of shoreline — the highest district-level erosion fraction in the state — with acute erosion stretches mapped along western and middle Hope Island, the eastern Coringa mangrove edge, and the Godavari river-mouth spit near Yanam [19]. Monitoring these rapid shoreline shifts directly supports **United Nations Sustainable Development Goal (SDG) 14** (*Life Below Water*), specifically **Target 14.2** (sustainable management and protection of marine and coastal ecosystems to strengthen resilience), while contributing to **SDG 13** (*Climate Action*) and **SDG 15** (*Life on Land*).

### 2.2 Ecological Importance and Pressures on Coringa Mangroves

Coringa Wildlife Sanctuary (`235.70 km²` / `23,570 ha` across Coringa, Coringa Extension, and Bhyravapalem Reserved Forests, surrounded by a `177.30 km²` notified Eco-Sensitive Zone [21]) forms the northern core of the `33,263 ha` Godavari mangrove complex — India's second-largest contiguous mangrove ecosystem after the Sundarbans [22]. Field floristic surveys record 15 true mangrove species across 8 families and 10 genera (led by *Avicennia marina*, *Avicennia officinalis*, *Excoecaria agallocha*, *Sonneratia apetala*, *Rhizophora apiculata*, and *Rhizophora mucronata*), 6 mangrove associates, and 6 marshgrasses [21, 29]. These forests act as physical bio-shields attenuating storm surges during Bay of Bengal cyclones (including the severe 1996 Kakinada cyclone `07B`, Phailin in 2013, Hudhud in 2014, and Phethai in December 2018), stabilise estuarine sediments, sequester blue carbon, and sustain coastal fisheries.

Simultaneously, the Godavari delta faces converging environmental and human stressors:
1. **Upstream sediment starvation:** Impoundment along the Godavari basin reduced annual suspended sediment load nearly threefold from `150.2 Mt yr⁻¹` (`1970–1979`) to `57.2 Mt yr⁻¹` (`2000–2006`), accelerating delta-front retreat [23].
2. **Aquaculture and industrial conversion:** Aquaculture across the Godavari Estuary nearly doubled from `6,388.62 ha` (`2000`) to `11,924.67 ha` (`2019`), with roughly `40%` of `1980–2019` aquaculture expansion replacing former mangrove land [14, 22].
3. **Episodic cyclonic scarping and tidal inundation:** High-energy storm events reshape Hope Island sand spit and erode seaward mudflat fringes.

### 2.3 Why Satellite Monitoring and Scope of This Work

Field-based beach profiling and mangrove inventories are logistically difficult across muddy, tidally inundated creeks and cannot reconstruct retrospective year-by-year dynamics at sub-decadal resolution. Open satellite constellations resolve this gap: ESA's Sentinel-2 pair provides free `10 m` visible/near-infrared and `20 m` short-wave infrared observations every ~5 days from `2015` onward [1], while Sentinel-1 C-band Synthetic Aperture Radar (SAR) penetrates monsoon clouds at `10 m` spacing [2].

This project delivers a **Technology Readiness Level 3 (TRL-3)** proof-of-concept workflow tailored to a single site — the **Coringa / Godavari delta (`2018–2025`)** — designed to be transparent, low-cost, and reproducible:
- **Spatial and temporal scope:** Expanded Coringa cutout (`82.15°E–82.40°E, 16.50°N–17.02°N`, `EPSG:32644`, `5,774 × 2,704` pixels at `10 m`) covering `2018–2025` dry-season (`Jan–Apr`) acquisitions using Sentinel-2 L2A and Sentinel-1 RTC/GRD (no Landsat data).
- **Outputs:** Annual water masks and shorelines, DSAS-style transect rates (`EPR` and `LRR` in `m yr⁻¹`), annual mangrove extent (`ha`), loss/gain/net change, per-patch NDVI health trajectories, a 7-band `U-Net` vs. spectral-index accuracy benchmark, and an interactive Streamlit + Folium + Plotly dashboard with CSV/GeoJSON exports.

---

## 3. Literature Survey

*(Incorporated directly from [literature.md](literature.md); Table T6 and references verified against primary DOIs.)*

### 3.1 Satellite Sensors and Cloud-Platform Compositing

Free, medium-resolution satellite archives make multi-year coastal monitoring practical without repeated field campaigns. The European Space Agency's Sentinel-2 constellation provides global multispectral coverage at `10 m` (Visible and Near-Infrared: `B2, B3, B4, B8`) and `20 m` (Red Edge and Short-Wave Infrared, including `B11`) with a 5-day revisit using two satellites [1]. In persistently cloudy deltaic regions during monsoon months, optical imagery alone leaves temporal gaps; Sentinel-1 C-band Synthetic Aperture Radar (SAR) operates day and night through cloud cover at `~10 m` ground range detected (GRD) resolution in Interferometric Wide Swath mode (`VV`/`VH` polarisations) [2].

Planetary-scale compositing across multi-year archives is handled in Google Earth Engine (GEE), which co-locates petabyte-scale satellite collections with parallel computation [3]. Rather than selecting single scenes that suffer from local clouds or extreme sun/sensor angles, annual compositing collapses each season into a single cloud-screened mosaic. In a controlled comparison of five Sentinel-2 `10 m` annual compositing rules for deep-learning mangrove mapping (`MAX-KNDVI`, `MAX-EVI`, negative-`NDWI`, `MAX-MFI`, and pixel-wise `Median`), Qian et al. [18] found that **median compositing** yielded the most stable and balanced mangrove segmentation (`90.1%` overall accuracy, $\kappa = 0.801$), supporting dry-season median compositing as a strong baseline choice.

### 3.2 Water Indices: NDWI vs. MNDWI

Spectral water indices separate water from land using band differences that exploit water's strong absorption at infrared wavelengths. McFeeters [4] introduced the Normalized Difference Water Index ($\text{NDWI} = (\text{Green} - \text{NIR}) / (\text{Green} + \text{NIR})$), where water exhibits positive values due to higher green reflectance and low NIR reflectance, while terrestrial vegetation has high NIR reflectance and negative NDWI. However, built-up surfaces, bright mud, and shallow turbid nearshore water often have positive Green–NIR values, producing false-positive water detections under McFeeters' NDWI [5].

Xu [5] replaced the NIR band with the Short-Wave Infrared (SWIR) band to define the Modified NDWI ($\text{MNDWI} = (\text{Green} - \text{SWIR}) / (\text{Green} + \text{SWIR})$). Because water absorbs SWIR even more strongly than NIR while built-up land and dry sediment reflect more strongly in SWIR than green light, MNDWI suppresses built-up noise and improves water-versus-land contrast in turbid coastal settings [5]. For Sentinel-2, Green (`B3`) and NIR (`B8`) are natively `10 m`, whereas SWIR1 (`B11`) is `20 m` and resampled to `10 m` when computing MNDWI.

### 3.3 Shoreline Extraction and Change-Rate Estimation

Automated shoreline extraction from water-index rasters commonly relies on Otsu's thresholding [6], which selects the intensity split that maximises between-class variance of a bimodal histogram without manual threshold tuning. Donchyts et al. [7] demonstrated planetary-scale surface-water change mapping in GEE by combining Landsat water indices with automated Otsu thresholding and edge refinement, while noting sensitivity to mixed pixels at `30 m` resolution, histogram multimodality, clouds, and dark shadows. Extending this paradigm to sandy coastlines in GEE using both Landsat and Sentinel-2, Vos et al. [8] developed **CoastSat**, which classifies pixels (sand, water, whitewash, other land), applies Otsu thresholding on MNDWI, and extracts sub-pixel shorelines via marching-squares contouring (`~10 m` accuracy). Rostami et al. [9] evaluated supervised Random Forest and Support Vector Machine classifiers on `2020–2021` Sentinel-2 monthly median composites in GEE for shoreline extraction prior to coastal change measurement.

Once multi-year shorelines are extracted, rates of shoreline retreat or accretion are quantified along shore-normal transects following the U.S. Geological Survey's Digital Shoreline Analysis System (DSAS v5.0) [10]. DSAS defines two complementary metrics: the **End Point Rate (EPR)**, equal to net distance divided by elapsed years between the earliest and latest shorelines (simple to compute, but ignores intermediate years), and the **Linear Regression Rate (LRR)**, the slope of an ordinary least-squares line fitted across all yearly shoreline intersections (uses all observations and reduces single-year tide or cloud noise) [10].

### 3.4 Mangrove Mapping and Godavari / Coringa Context

At global scale, the Global Mangrove Watch (GMW) initiative established a 2010 mangrove baseline of `137,600 km²` (`94.0%` overall accuracy across 20 validation sites) by combining L-band SAR (ALOS PALSAR) with optical Landsat data [11]. Version 3.0 of GMW [12] extended the global record across `1996–2020` using L-band SAR mosaics (JERS-1, ALOS PALSAR, ALOS-2 PALSAR-2), and the newer `v4.1.12` annual timeseries extends mangrove extent through `2025` (`CC BY 4.0`) [24]. While global baselines are indispensable for regional reporting and training-label bootstrapping, coarse `~25–30 m` pixels can miss narrow creek-bank mangrove strips, and label noise must be audited locally before fine-scale site analysis.

At the Coringa / Godavari delta site in Andhra Pradesh, prior geospatial studies and official government inventories document highly dynamic shoreline migration and vegetation trajectories. Sharma and Patnaik [13] analysed a `20.5 km` mangrove shoreline stretch inside Kakinada Bay across `1977–2013` using Landsat imagery and DSAS transects at `500 m` intervals, reporting substantial seaward mangrove expansion alongside localised erosion (mean erosion `-5.19 m yr⁻¹`, mean accretion `+14.83 m yr⁻¹`). Over `1937–2019` across the Godavari Estuary, Dev Roy and Trivedi [14] documented `~3.84 km` northward/northwest elongation of Hope Island spit and found aquaculture expansion from `6,388.62 ha` (`2000`) to `11,924.67 ha` (`2019`), while Jayakumar [22] reported dense and sparse mangrove recovery from `15,024 ha` (`1977`) to `19,694 ha` (`2012`). Complementary multi-decadal Godavari shoreline studies report `-1.6 m yr⁻¹` mean LRR (`-3.9 m yr⁻¹` cumulative EPR) across EGREE (`1977–2015`) [25], peak erosion up to `-28.64 m yr⁻¹` (EPR) / `-31.27 m yr⁻¹` (LRR) along Uppada–Gadimoga–Korangi (`1972–2022`) [26], and official FSI ISFR `2023` district cover of `113.79 km²` in Kakinada, `74.42 km²` in Dr. B.R. Ambedkar Konaseema, and `3.19 km²` in Yanam (`191.40 km²` / `19,140 ha` delta core) [27]. None of these studies provide post-2019 annual `10 m` Sentinel-2/1 monitoring coupled with NDVI patch health trajectories, a head-to-head U-Net benchmark, and an interactive web dashboard.

### 3.5 U-Net Semantic Segmentation and Class-Imbalance Losses

Index thresholds treat each pixel independently and often confuse inundated mudflats, shadowed canopies, or adjacent agricultural crops with mangroves. Ronneberger et al. [15] introduced **U-Net**, a symmetric encoder–decoder convolutional network with skip connections that preserves fine spatial boundaries while integrating multi-scale context from small image patches. In remote sensing, Qian et al. [18] applied a ResNet-34 encoder U-Net to `10 m` Sentinel-2 annual composites to map national mangrove dynamics in China (`2019–2023`), showing sensitivity to compositing strategy under tidal, cloud, and adjacent-vegetation confusion.

Coastal wetland patches frequently exhibit strong class imbalance because mangrove belts occupy a small fraction of a coastal tile relative to open water and inland land cover. Standard cross-entropy loss can be dominated by majority background classes. Two loss functions address this directly: **Dice loss**, introduced for segmentation by Milletari et al. [16] to directly optimise overlap ($2|P \cap G| / (|P| + |G|)$) between predicted and ground-truth masks, and **Focal loss**, introduced by Lin et al. [17], which multiplies cross-entropy by $(1 - p_t)^\gamma$ to down-weight well-classified background pixels and concentrate gradients on hard boundary pixels.

### 3.6 Gap Addressed by This Project

Existing studies largely separate shoreline kinematics (e.g., CoastSat [8], DSAS [10], Coringa Landsat migration [13]), global mangrove extent maps (GMW [11, 12, 24]), and deep-learning mangrove segmentation (Qian et al. [18]). Few lightweight, open-source workflows combine (i) `10 m` Sentinel-2 dry-season imagery and Sentinel-1 SAR support compatible with Google Earth Engine, (ii) a transparent water-index and coastal-strip mangrove baseline with per-patch NDVI health tracking, (iii) an explicit head-to-head comparison against a 7-band (`B2, B3, B4, B8, B11, NDVI, NDWI`) U-Net trained with Dice/Focal loss and a held-out year, and (iv) an interactive Streamlit + Folium dashboard for visual inspection and CSV/GeoJSON export on the Coringa / Godavari delta for `2018–2025`.

#### Table T6: Literature Comparison

| Source | Data | Method | Key Limit (relative to IOMP 203) |
|---|---|---|---|
| McFeeters (1996) [4]; Xu (2006) [5] | Multispectral optical (Green, NIR, SWIR) | Spectral ratios (`NDWI`, `MNDWI`) | Per-pixel thresholds only; NDWI confuses built-up/turbid water; no spatial context or shoreline rates |
| Donchyts et al. (2016) [7] | Landsat (`30 m`) in GEE | Water index + Otsu thresholding | `30 m` mixed pixels miss narrow creeks; unimodal/shadow landscapes destabilise global Otsu |
| Vos et al. (2019) [8] (*CoastSat*) | Landsat + Sentinel-2 in GEE | Pixel classifier + Otsu on `MNDWI` + sub-pixel contouring | Designed for sandy beaches; does not map mangrove extent, loss/gain, or NDVI health |
| Rostami et al. (2023) [9] | Sentinel-2 monthly medians (`2020–2021`) in GEE | Supervised Random Forest & SVM shoreline extraction | Requires supervised training samples; does not evaluate U-Net or mangrove health |
| Himmelstoss et al. (2018) [10] (*DSAS v5.0*) | Historical shoreline vectors | Shore-normal transects; EPR and LRR change rates | Rate-calculation tool only; requires external shoreline extraction and ArcGIS desktop |
| Bunting et al. (2018, 2022) [11, 12] (*GMW*) | L-band SAR + Landsat (`2010`; `1996–2020`) | Automated global mangrove classification (`~25 m`) | `~25 m` resolution misses thin strips; coarse change epochs without `10 m` NDVI health or shoreline rates |
| Sharma & Patnaik (2022) [13] | Landsat (`1977–2013`), Coringa Bay | Shoreline delineation + DSAS (`500 m` transects) | `30 m` resolution, ends in 2013, no Sentinel-1/2, U-Net comparison, or interactive dashboard |
| Dev Roy & Trivedi (2023) [14] | Topo maps + satellite imagery (`1937–2019`), Godavari | Multi-decadal LULC and shoreline geomorphology | Decadal intervals stopping in 2019; no annual `10 m` index/U-Net pipeline or web dashboard |
| Qian et al. (2026) [18] | Sentinel-2 `10 m` annual composites (`2019–2023`) | Five compositing rules + ResNet-34 U-Net | Mangrove extent only; no coupled shoreline change-rate transects or interactive dashboard |

---

## 4. Problem Statement and Objectives

### 4.1 Problem Statement

Unchecked shoreline erosion and mangrove degradation along the Coringa / Godavari delta threaten coastal habitats and adjacent communities, yet localized annual quantification at `10 m` resolution remains fragmented across static national reports and closed workflows. This project asks: **how much did the Coringa / Godavari delta shoreline migrate (`m yr⁻¹`) and how much did mangrove area (`ha`) and canopy NDVI change annually from `2018` to `2025`, and can a 7-band U-Net improve water/mangrove segmentation accuracy over a spectral-index baseline?**

### 4.2 Objectives

1. **Build cloud-free yearly Sentinel-2 (and auxiliary Sentinel-1) datasets (`2018–2025`):** Harmonise `Jan–Apr` dry-season optical reflectance (`B2, B3, B4, B8, B11`, `SCL` cloud masking) and C-band SAR (`VV`/`VH`) onto a co-registered `10 m` `EPSG:32644` grid, with RGB sanity previews per year.
2. **Produce a consistent water mask and shoreline per year:** Compute `NDWI` and `MNDWI` and apply a pooled Otsu threshold across `2018–2025` to eliminate inter-annual mudflat threshold drift, extracting annual vector shorelines (`shorelines.geojson`).
3. **Compute shoreline change rates along shore-normal transects:** Construct a cleaned, sea-to-right coastal baseline in `EPSG:32644` and compute `EPR` and `LRR` (`m yr⁻¹`) along transects spaced every `50–100 m`, quantifying tidal and positional error against reference shorelines/OSM coastlines.
4. **Map mangrove extent, turnover, and NDVI patch health:** Isolate vegetated non-water pixels (`NDVI >= 0.35`) within a `6,000 m` baseline-anchored OSM coastal strip (`src/mangrove.py` defaults to `2,000 m`), measure yearly area (`ha`), loss/gain/net change, per-patch NDVI trends, and class-wise Sentinel-1 backscatter (`dB`).
5. **Train and benchmark a 7-band U-Net against the index baseline:** Train `smp.Unet` (`ResNet-34`) on `256 × 256` patches (`B2, B3, B4, B8, B11, NDVI, NDWI`) using `2018–2024` data and evaluate both U-Net and the index baseline on held-out `2025` and independent `GMW v4.0` accuracy points (`IoU`, per-class `F1`, confusion matrix, shoreline error in metres).
6. **Deliver an interactive dashboard and reproducible artifacts:** Provide a Streamlit + Folium (`DualMap`) + Plotly application supporting year selection, hotspot filtering, Before/After visual comparison, and CSV/GeoJSON exports without fabricating missing validation metrics.

---

## 5. Methodology

The end-to-end architecture spans data ingestion, spectral baseline processing, deep-learning segmentation, quantitative validation, and interactive delivery (**Figure F2**).

![End-to-end project workflow for IOMP 203](figures/f2_workflow.png)  
*Figure F2: End-to-end data acquisition, spectral index & DSAS baseline, 7-band U-Net branch, validation, and Streamlit dashboard workflow on the `EPSG:32644` `10 m` grid.*

### 5.1 Study Area

The study targets the **Coringa Wildlife Sanctuary (CWS) and Godavari River delta** on the east coast of India (Andhra Pradesh). Initially, `src/gee_composites.py` defined a compact bounding box `AOI_BOUNDS = (82.20, 16.70, 82.40, 16.90)` (`471.72 km²` in `EPSG:32644`). Cross-checking against `ESA WorldCover` (`2020/2021`) and `GMW v4.1.12` (`2018–2025`) in `data/coringa_sources/labels/NOTES.md` revealed that this initial box captures only `~63%` of Godavari delta mangroves (`12,797–13,328 ha`), bisects northern Hope Island spit (`16.854°N–16.994°N`), and omits southern CWS creeks plus the Gautami and Nilarevu distributary mouths below `16.70°N`.

Accordingly, the real-data pipeline uses the **expanded Coringa / Gautami–Nilarevu study AOI**: `(82.15°E, 16.50°N, 82.40°E, 17.02°N)` (`1,533.37 km²` in `EPSG:32644`; snapped UTM bounds `[622400.0, 1824580.0, 649440.0, 1882320.0]`, `5,774 × 2,704` pixels at `10 m`), which fits wholly inside Sentinel-2 MGRS tile `44QPD` while covering Kakinada Bay, Hope Island spit, Yanam, Coringa WLS, and the Gautami/Nilarevu mouths (`19,273–20,972 ha` reference mangrove extent; **Figure F1**).

![Coringa Wildlife Sanctuary and Godavari Delta study area](figures/f1_study_area.png)  
*Figure F1: Study area map showing the legacy `471.7 km²` AOI (dashed orange), the expanded `1,533.4 km²` study AOI (white border), OpenStreetMap boundaries for Coringa WLS (cyan) and Hope Island (red), the 4-segment smoothed coastal baseline (purple), and `GMW v4.1.12` `2025` mangrove cover (green) overlaid on the `2025-02-13` Sentinel-2 L2A RGB image (`EPSG:32644`).*

#### Table T1: Study Area, Data Sources, and Annual Cutout Inventory (`report/tables/t1_study_area.csv`)

| Item | Specification / Source | Temporal Span | Spatial Grid / Resolution | Licence & Attribution |
|---|---|---|---|---|
| **Primary Study AOI** | Expanded Coringa / Godavari Delta `(82.15°E–82.40°E, 16.50°N–17.02°N)` | `2018–2025` | `EPSG:32644`, `5,774 × 2,704` px (`10 m`), `1,533.37 km²` | Project AOI (`labels/aoi_bounds.geojson`) |
| **Optical Imagery** | Sentinel-2 L2A (`Tile 44QPD`, `220` STAC items, Jan–Apr dry season; GEE `COPERNICUS/S2_SR_HARMONIZED`) | `2018–2025` (annual cutouts) | `10 m` (`B2,B3,B4,B8`); `20 m → 10 m` nearest (`B11, SCL`) | Copernicus Sentinel Data Terms |
| **SAR Backscatter** | Sentinel-1 RTC (`Relative Orbit 19`, descending, `101` STAC items; GEE `COPERNICUS/S1_GRD`) | `2018–2025` (annual cutouts) | `10 m` IW dual-pol `VV, VH` (`float32` linear $\gamma^0$) | Copernicus Sentinel Data Terms |
| **Annual Mangrove Labels** | Global Mangrove Watch (`GMW`) `v4.1.12` rasters (`2018–2025`) & vectors (`2020`, `2025`) [24] | `2018–2025` | `0.000269469°` (`~30 m`), `EPSG:4326` → `10 m` nearest | `CC BY 4.0` (Bunting et al., 2026) |
| **Land Cover Benchmark** | ESA WorldCover `2020 v100` & `2021 v200` (Class `95` = Mangroves, Class `80` = Water) | `2020`, `2021` | `10 m` (`1/12000°`), `EPSG:4326` → `10 m` nearest | `CC BY 4.0` (ESA WorldCover consortium) |
| **Point Validation Set** | GMW `v4.0` Reference Accuracy Points (`1,000` pts in Godavari; `958` inside S2 grid) | `2020` baseline | Vector points (`454` Mangrove, `504` Other in grid) | `CC BY 4.0` (Zenodo `23806787`) |
| **Shoreline & Boundaries** | OpenStreetMap `natural=coastline` (`42` ways, `134,785.59 m`) & `36` wetland polygons | Live extract (`2026-12-21`) | Vector (`EPSG:4326` & `EPSG:32644`) | `ODbL 1.0` (`© OpenStreetMap contributors`) |
| **High-Res Reference Dates** | Esri World Imagery Wayback (`60/119` `2018–2025` releases metadata-only; zero tiles downloaded) | `2013–2025` captures | `0.31–0.50 m` metadata (`SRC_DATE`, `SRC_ACC` `5–10.2 m`) | Esri Master License Agreement |
| **Tide & Sea Level** | INCOIS Kakinada radar gauge (`kaki`, `26,182` obs, 30-day) & PSMSL (`414`, `1944`) | `2026-11–12` (INCOIS); `2018–2023` (PSMSL) | Point tide stations (`1.85 m` 30-day span) | INCOIS / MoES & PSMSL / UHSLC |
| **Official Benchmarks** | MoEFCC `S.O. 3922(E)`, FSI ISFR `2019–2023`, NCCR Shoreline Atlas & Lok Sabha Q541/Q322 | `1987–2023` | Gazette & district statistics | Government of India public records |

| Year | Sentinel-2 Scene UTC | PB | BOA Sub. | Cloud (%) | Valid `SCL {2,4,5,6,7}` (%) | Sentinel-1 Orbit 19 UTC | S1 Valid (%) |
|---:|---|---|---:|---:|---:|---|---:|
| `2018` | `2018-02-25T04:57:51Z` | `02.12` | `0` | `0.0170` | `99.893` | `2018-02-24T00:22:20Z` | `99.999` |
| `2019` | `2019-03-17T04:56:59Z` | `02.12` | `0` | `0.0377` | `99.425` | `2019-03-15T00:22:26Z` | `99.9995` |
| `2020` | `2020-03-26T04:56:51Z` | `02.12` | `0` | `0.0495` | `99.769` | `2020-03-21T00:22:51Z` | `100.000` |
| `2021` | `2021-03-06T04:56:59Z` | `02.12` | `0` | `0.0211` | `99.874` | `2021-03-04T00:22:56Z` | `100.000` |
| `2022` | `2022-01-30T05:00:29Z` | `04.00` | `1000` | `0.0147` | `99.987` | `2022-01-22T00:23:03Z` | `100.000` |
| `2023` | `2023-03-01T04:57:21Z` | `05.10` | `1000` | `0.0056` | `99.981` | `2023-03-06T00:23:10Z` | `100.000` |
| `2024` | `2024-03-30T04:56:59Z` | `05.10` | `1000` | `0.1384` | `99.737` | `2024-04-05T00:23:16Z` | `100.000` |
| `2025` | `2025-02-13T04:58:29Z` | `05.11` | `1000` | `0.5713` | `99.954` | `2025-02-11T00:23:08Z` | `100.000` |

### 5.2 Data Acquisition and Technical Caveats

While `src/gee_composites.py` implements cloud-native GEE `COPERNICUS/S2_SR_HARMONIZED` and `COPERNICUS/S1_GRD` dry-season compositing and tiled Google Drive export, `ee.Initialize()` during initial pipeline acquisition was blocked by a missing Google Cloud `--project` ID even where OAuth tokens could refresh cleanly (later resolved by adding `--project` / `initialize_ee(project=...)` in `src/gee_composites.py` and authenticating project `cemt-iomp-203`, while the live GEE export path remains unexecuted). To enable reproducible execution on real observations without synthetic fabrication, co-registered `2018–2025` dry-season (`Jan–Apr`) Sentinel-2 L2A and Sentinel-1 RTC cutouts were archived locally via Microsoft Planetary Computer anonymous SAS signing (`data/coringa_sources/imagery/`), matching the exact GEE band schema and `EPSG:32644` `10 m` grid (`manifest.json`). Four critical harmonization caveats govern data ingestion:
1. **Surface reflectance scaling & Baseline `04.00+` offset:** Sentinel-2 L2A cutouts (`uint16`, `nodata = 0`) already have ESA's post-2022 `+1000` BOA offset subtracted (`BOA_OFFSET_SUBTRACTED='1000'` for `2022–2025`, `'0'` for `2018–2021`). Valid pixels (`raw > 0`) are divided by `10000.0` to match `COPERNICUS/S2_SR_HARMONIZED` `[0, 1]` reflectance.
2. **Sen2Cor `SCL = 2` mixed dark pixels (`PB 02.12`):** In `2018–2021` (`Processing Baseline 02.12`), Sen2Cor labels `769,340–1,081,888` pixels per scene (`5.0–6.9%` of clear AOI pixels; `3,563,848` pooled pixel-years across `2018–2021`, `1,430,480` unique pixels) as `SCL = 2` (*Dark Area Pixels*), whereas `2022–2025` (`PB >= 04.00`) label `< 0.2%` as `SCL = 2`. Direct overlay against `ESA WorldCover 2020 v100` and `2021 v200` shows these `PB 02.12` `SCL = 2` pixels are dominated by cropland (`Class 40`: `43.17–53.78%` pooled), permanent water (`Class 80`: `12.91–27.86%`), tree cover (`Class 10`: `10.34–10.85%`), herbaceous wetland/bare ground, and mangroves (`Class 95`: `5.17–5.20%`, matching `scripts/run_coringa_baseline.py`). Excluding `SCL = 2` therefore drops genuine estuarine water, mangrove canopy, and dark agricultural pixels in `2018–2021`; local pipeline ingestion retains `SCL in {2, 4, 5, 6, 7}` (`> 99.4%` clear AOI coverage across all 8 years; actual clouds/cirrus `SCL in {8, 9, 10}` `< 0.25%`).
3. **Sentinel-1 linear $\gamma^0$ conversion:** Planetary Computer `sentinel-1-rtc` cutouts store linear $\gamma^0$ power (`float32`, `nodata = -32768.0`), whereas GEE `COPERNICUS/S1_GRD` provides log-scaled backscatter. After masking `<= 0` and `-32768.0`, local analysis converts $\gamma^0_{\text{dB}} = 10 \log_{10}(\gamma^0)$. Note that `2018` and `2019` cutouts mosaic two consecutive same-pass orbit-19 slices (`99.999%` valid coverage).
4. **Discrete label resampling:** `GMW v4.1.12` (`nodata = 0.0`, foreground `arr == 1`) and `ESA WorldCover` (`class == 95`) rasters are reprojected from `EPSG:4326` onto the `5,774 × 2,704` `EPSG:32644` grid strictly with `Resampling.nearest`.

### 5.3 Preprocessing and Cloud-Free Composites

Following Qian et al. [18] and `src/gee_composites.py`, dry-season imagery (`DRY_MONTHS = (1, 4)`, Jan–Apr) minimizes northeast and southwest monsoon cloud contamination while preserving stable foliar phenology. In GEE mode (`dry_season_composite`), scenes with `CLOUDY_PIXEL_PERCENTAGE < 60` are filtered pixel-wise by `SCL`, divided by `10000`, reduced via pixel-wise `.median()`, and exported with `noData = -9999.0`. In local cutout mode, each annual scene selects the cleanest Jan–Apr orbit-119 overpass (`0.006%–0.571%` scene cloud cover), paired with an orbit-19 Sentinel-1 RTC acquisition within `1.2–8.2` days (`imagery/NOTES.md`).

### 5.4 Spectral Indices

Normalised difference indices are computed in `float32` using a zero-denominator guard (`_norm_diff`: returns `NaN` when `a + b == 0` or either band is non-finite in `src/mangrove.py` / `src/unet.py`, or `0.0` in EE `.normalizedDifference()`).

#### Table T2: Spectral Indices and Sentinel-2 / Sentinel-1 Band Mapping (`report/tables/t2_indices_bands.csv`)

| Index / Quantity | Formula | Sentinel-2 / S1 Bands | Native Res. | Physical Role in IOMP 203 |
|---|---|---|---|---|
| **NDVI** | $\dfrac{\text{NIR} - \text{Red}}{\text{NIR} + \text{Red}}$ | `(B8 - B4) / (B8 + B4)` (`842 nm, 665 nm`) | `10 m` | Separates dense mangrove canopy ($\ge 0.35$) from bare mudflats and water; tracks per-patch health |
| **NDWI** (McFeeters [4]) | $\dfrac{\text{Green} - \text{NIR}}{\text{Green} + \text{NIR}}$ | `(B3 - B8) / (B3 + B8)` (`560 nm, 842 nm`) | `10 m` | Open-water vs. vegetation contrast; 7th input channel for `smp.Unet` alongside `B2,B3,B4,B8,B11,NDVI` |
| **MNDWI** (Xu [5]) | $\dfrac{\text{Green} - \text{SWIR1}}{\text{Green} + \text{SWIR1}}$ | `(B3 - B11) / (B3 + B11)` (`560 nm, 1610 nm`) | `10 m` (`B11` `20 m → 10 m`) | Pooled Otsu water masking (`thr = 0.081790`) and shoreline extraction over turbid estuarine water |
| **SAR Backscatter ($\text{dB}$)** | $10 \log_{10}(\gamma^0)$ | `S1 VV, VH` (C-band `5.405 GHz`, `IW`) | `10 m` | Cloud-free backscatter summary across water, mangrove, and non-mangrove land classes |
| **SCL** | Keep `{2, 4, 5, 6, 7}` | Sen2Cor Scene Classification (`0–11`) | `20 m → 10 m` | Masks clouds/shadows/cirrus while preserving `PB 02.12` dark coastal water (`SCL = 2`) |

### 5.5 Pooled Otsu Water Masking

For a 256-bin histogram of valid `MNDWI` values with counts $c_i$ and bin centers $x_i$, Otsu's criterion [6] chooses the threshold $t^*$ maximizing between-class variance:
$$\sigma_B^2(t) = w_0(t)\, w_1(t)\, \left(\mu_0(t) - \mu_1(t)\right)^2$$
where $w_0, w_1$ and $\mu_0, \mu_1$ are the cumulative weights and means below and above $t$. In `src/gee_composites.py:otsu_threshold`, tied maxima are averaged across all equal-variance centers rather than taking the leftmost edge, preventing flat bimodal plateaus from misclassifying mudflats (`MNDWI ≈ -0.15`) as water.

Crucially, computing an independent threshold per year introduces threshold drift when suspended sediment or tidal exposure shifts slightly from year to year, manufacturing spurious shoreline motion and fake mangrove loss/gain. To prevent this, `src/mangrove.py:_shared_otsu_threshold` pools finite `MNDWI` pixels across all `2018–2025` scenes into one shared histogram (`shared_water_threshold=True`), yielding a single global threshold **`t* = 0.081790`** applied uniformly to produce `data/water_masks/water_{year}.tif` (`uint8`, `1 = water`, `0 = non-water`, `255 = nodata`). Residual false positives or dropouts remain possible on inundated mudflats, aquaculture ponds, or offshore sun-glint swaths.

### 5.6 Shoreline Extraction, DSAS Transects, and Tidal Uncertainty

Shorelines are extracted from each yearly water mask using marching-squares contouring (`skimage.measure.find_contours` at `level = 0.5`) in `src/shoreline.py:extract_shoreline`. Masked/clouded pixels (`NaN` or raster `nodata = 255`) are passed via `MaskedArray` → `NaN` so `find_contours` skips gaps rather than drawing spurious closed loops around clouds. Prior to contouring in `scripts/run_coringa_baseline.py`, the primary ocean-connected water body is isolated and open-sea east-boundary sun-glint holes (`x > 646,029 m` east of Coringa land) and small interior pits (`<= 2,000 px`) are filled (`_clean_ocean_for_shoreline`), keeping line components with length $\ge 1,500\text{ m}$ (`SHORELINE_MIN_LEN_M = 1500.0`).

To compute shore-normal change rates (`src/shoreline.py:make_transects`):
1. A clean 4-segment smoothed coastal baseline (`data/baseline_coringa.geojson`, `EPSG:32644`, total length `123.40 km`) is constructed from `osm_coringa_coastlines_utm44n.geojson`: `gautami_outer` (`56.19 km`, `550 m` seaward shift), `coringa_kakinada_bay` (`34.22 km`, `350 m` shift), `hope_island_outer` (`16.15 km`, `500 m` shift after trimming `500 m` at spit tips to eliminate `source=PGS` loops), and `hope_island_bay` (`16.84 km`, `400 m` shift). Every segment is oriented so **land lies to the left and sea lies to the right** (`nx, ny = ty/||t||, -tx/||t||`).
2. Perpendicular transects are cast every `100 m` along each continuous baseline segment (`1,236` transects total; segment `half_length_m` `900–1,600 m` to span active spit migration without cross-channel interference), intersecting each yearly shoreline (`transect_intersections` selects the crossing closest to the transect origin). Signed offsets $d_t$ (`m`) are positive seaward (accretion) and negative landward (erosion).
3. Per transect (`compute_rates`), **End Point Rate** and **Linear Regression Rate** are computed when at least two years intersect:
$$\text{EPR} = \frac{d_{\text{last}} - d_{\text{first}}}{t_{\text{last}} - t_{\text{first}}} \quad [\text{m yr}^{-1}], \qquad \text{LRR} = \text{slope}\!\left(\text{OLS}(t, d_t)\right) \quad [\text{m yr}^{-1}]$$

**Tide-handling statement:** Kakinada exhibits a semi-diurnal micro-to-lower-mesotidal regime (`~1.34 m` mean spring tide range; `1.85 m` 30-day observed span `[0.74, 2.59] m` on INCOIS radar gauge `kaki`, `shorelines_and_tides/NOTES.md`). Across gentle delta foreshores ($\beta \le 1^\circ$), horizontal waterline shift follows $\Delta X = \Delta Z / \tan\beta$ (`~77 m` for `1.34 m` tide at $1^\circ$). Because historical `2018–2025` hourly Kakinada tide records require delayed-mode INCOIS request and are absent from PSMSL/UHSLC, no explicit tide-height correction is applied; accordingly, apparent inter-annual displacements smaller than `~15–20 m` (`< 2–3 m yr⁻¹` over 7 years) sit within combined tidal and `10 m` sub-pixel uncertainty.

### 5.7 Mangrove Extent, Change Accounting, and Patch Health

To separate tidal mangroves from inland irrigated cropland, `src/mangrove.py:analyze_mangroves` restricts vegetation classification to a coastal buffer anchored to the baseline shoreline (`exclude_water = False`), preventing shoreline retreat from sliding the buffer inland over paddy fields in later years. While `src/mangrove.py` defaults to `DEFAULT_STRIP_WIDTH_M = 2000.0 m`, the Coringa delta reserve forests extend several kilometres landward from outer coasts and major bays; therefore, `scripts/run_coringa_baseline.py` constructs a `6,000 m` buffer (`COASTAL_STRIP_WIDTH_M = 6000.0 m`) from `osm_coringa_coastlines_utm44n.geojson` (`data/water_masks/coastal_strip.tif`). Inside this strip, mangrove pixels are defined as:
$$\text{Mangrove}_y = \text{valid}_y \land \text{strip} \land (\neg \text{water}_y) \land (\text{NDVI}_y \ge 0.35)$$
where `0.35` sits centrally inside the published Coringa mangrove NDVI range (`0.15–0.64`) [28].

Year-to-year and start-to-end turnover (`compare_masks`) restricts both masks to their mutually valid pixel intersection (`valid_before & valid_after`), guaranteeing exact accounting consistency:
$$\text{Area}_{\text{after}} - \text{Area}_{\text{before}} \equiv \text{Gain} - \text{Loss} \equiv \text{Net Change} \quad [\text{ha}]$$
Connected mangrove regions across the `2018–2025` union mask with at least `100` pixels (`>= 1.0 ha`, `min_patch_pixels = 100`) are indexed via `label_patches` (`127` patches), and `patch_stats` / `_summarize_patch_trends` compute annual patch area (`ha`), mean `NDVI`, and ordinary least-squares `NDVI` slope (`yr⁻¹`) per patch. Additionally, Sentinel-1 RTC `VV` and `VH` (`dB`) statistics (`report/tables/s1_backscatter_summary.csv`) are stratified across `water`, `mangrove_baseline`, `other_land`, and `mangrove_gmw` classes.

### 5.8 U-Net Semantic Segmentation and Validation Protocol

To evaluate whether spatial context reduces mudflat and crop confusion relative to pixel-wise thresholds, `src/unet.py` trains a 3-class encoder–decoder `smp.Unet` (`ResNet-34` backbone):
- **Input tensor `(7, 256, 256)` (`float32`):** Five optical bands (`B2, B3, B4, B8, B11`) plus `NDVI` and `NDWI` (`UNET_BANDS`), replacing non-finite values with `0.0` while propagating valid masks.
- **Label mask `(256, 256)` (`int64`):** Built via `build_label_mask(water_mask, gmw_mangrove_mask, valid)`: `0 = other`, `1 = water` (from the identical pooled Otsu `water_{year}.tif` mask used by the baseline), `2 = mangrove` (from `GMW v4.1.12` nearest-resampled to `10 m`), and `255 = ignore`.
- **Patch sampling & temporal hold-out:** `extract_patches` slices `256 × 256` tiles with `min_foreground_pixels > 0` to counter class imbalance against open ocean/inland backgrounds. `scripts/run_unet_coringa.py` supplements grid tiling with `stride = 128` mangrove oversampling, inland hard-negative patch sampling, and `D4` dihedral flips/rotations, yielding **`1,254`** training patches across `2018–2024` while holding out **`2025`** (`250` validation patches and the full `5,774 × 2,704` scene) strictly unseen for temporal generalisation testing.
- **Training & losses:** Trained on Apple Silicon `mps` for `16` epochs (`batch_size = 16`) using `smp.losses.DiceLoss` in multiclass mode (`from_logits=True`, `ignore_index=255`), `AdamW` (`lr = 5e-4`), `CosineAnnealingLR` decay, and locally cached offline `imagenet` ResNet-34 encoder weights (verified with `HF_HUB_OFFLINE=1`; offline `encoder_weights=None` fallback supported). Best checkpoint weights (`data/unet_coringa_best.pt`, `93 MB`) were selected by minimum validation loss / peak validation `IoU` (achieved at Epoch `9`).
- **Unified evaluation (`src/metrics.py`):** Both the index baseline (`NDVI >= 0.35`, `6 km` OSM coastal strip, pooled Otsu `0.081790`) and the trained U-Net (`945`-tile full-scene inference) are evaluated identically on held-out `2025` against `GMW v4.1.12` + `water_2025.tif` (`15,605,772` valid pixels) and against the `958` in-grid `GMW v4.0` accuracy points (`454` Mangrove, `504` Other) using per-class `IoU`, `F1`, `Precision`, `Recall`, `Confusion Matrix`, and vector `shoreline_error` (`1 km` OSM corridor and `1,106–1,113` transects in metres).

---

## 6. Implementation

### 6.1 Software Stack and Verified Environment

All pipeline modules, tests, and the interactive dashboard run inside a dedicated Python virtual environment (`.venv`, Python `3.13.5`, verified via `pip check` with zero broken dependencies). Table 6.1 documents the exact installed library versions observed directly in `.venv`.

#### Table 6.1: Verified Software Environment (`.venv`, Python `3.13.5`)

| Library / Package | Verified Version | Role in Project |
|---|---:|---|
| `python` | `3.13.5` | Core runtime (macOS, Apple Clang 16.0.0) |
| `earthengine-api` | `1.7.57` | GEE dry-season S2/S1 compositing, Otsu histogramming, tiled Drive export |
| `geemap` | `0.39.1` | Optional interactive GEE notebook tooling |
| `rasterio` | `1.5.2` | GeoTIFF I/O, band metadata, `Resampling.nearest` CRS reprojection, affine transforms |
| `geopandas` | `1.2.1` | GeoJSON/GPKG vector loading, CRS reprojection (`EPSG:32644` ↔ `EPSG:4326`) |
| `shapely` | `2.2.0` | Line contouring, normal transects, intersections, Hausdorff & nearest distance |
| `pyproj` | `3.8.0` | Projected-CRS verification and metre-unit conversion |
| `numpy` | `2.5.5` | Vectorised reflectance scaling, indices, `MaskedArray`, confusion matrices |
| `pandas` | `3.1.2` | Yearly mangrove stats, per-patch trends, transect tables, validation summaries |
| `scipy` | `1.18.1` | Euclidean distance transform (`distance_transform_edt`) for coastal strip buffering |
| `scikit-image` | `0.26.0` | Sub-pixel marching-squares contouring (`find_contours`) and connected-component labeling (`measure.label`) |
| `torch` | `2.16.0` | PyTorch tensor execution, MPS/CPU training loop, `AdamW` optimisation |
| `segmentation-models-pytorch` | `0.6.0` | `smp.Unet` (`ResNet-34`) architecture, `DiceLoss`, `FocalLoss` |
| `streamlit` | `1.68.0` | Multi-tab web UI, sidebar controls, caching, download endpoints, `AppTest` |
| `folium` / `streamlit-folium` / `branca` | `1.0.0` / `0.28.1` / `0.8.2` | Interactive satellite maps, synchronized `DualMap`, colormaps, `LayerControl` |
| `plotly` | `7.2.0` | Interactive bar, trendline, histogram, and per-patch health figures |
| `matplotlib` / `Pillow` | `3.11.2` / `13.0.0` | Static publication figures (`F1–F10`) and PNG processing |

*(Note: `scikit-learn` is intentionally not required; `src/metrics.py` implements confusion matrices and per-class metrics directly with `numpy.bincount` and `pandas`.)*

### 6.2 Repository Layout and Pipeline Stages

The codebase follows a modular separation across six directories:
- **`src/` (Core reusable library):**
  - `src/gee_composites.py` (`623` lines): Defines `AOI_BOUNDS` and `CORINGA_EXPANDED_AOI_BOUNDS` (`--aoi expanded` / `--aoi-bounds`), `SCL` cloud masking (`--include-scl2`), `--project` / `initialize_ee(project=...)` GCP selection, `B2..B11` reflectance scaling, `NDVI/NDWI/MNDWI` computation, pure-Python `otsu_threshold` with tied-max midpoint averaging, Sentinel-1 `IW` `VV`/`VH` edge-masked median composites, RGB thumbnail previews, and `noData=-9999.0` tiled Drive exports.
  - `src/shoreline.py` (`260` lines): Reads water masks as `MaskedArray`, skips nodata/NaN gaps during `find_contours`, enforces projected CRSes, casts shore-normal transects (`make_transects`), intersects annual shorelines (`transect_intersections`), and computes `epr` / `lrr` (`compute_rates`).
  - `src/mangrove.py` (`599` lines): Computes pooled multi-year Otsu water thresholds (`_shared_otsu_threshold`), anchors the `2,000 m` inland coastal strip, extracts default (`NDVI >= 0.35`) and sensitivity-tuned (`extract_mangrove_mask_tuned`, `water_distance_m`) mangrove masks, enforces mutually valid pixel change accounting (`compare_masks`, incl. `common_valid` net change), and extracts connected-patch `NDVI` trends (`MangroveAnalysis`).
  - `src/metrics.py` (`365` lines): Computes per-class `IoU`, `F1`, `precision`, `recall`, `confusion_matrix`, bidirectional `shoreline_error`, and CRS-validated metre-unit `transect_shoreline_error`.
  - `src/unet.py` (`326` lines): Loads 5/7/8-band GeoTIFFs into 7-channel stacks (`load_unet_raster`), builds 3-class masks (`build_label_mask`), samples `256 × 256` foreground patches, performs temporal year-holdout splitting (`split_by_year`), trains `smp.Unet` (`fit_unet`), and runs `evaluate_segmentation`.
  - `src/tide.py` (`33` lines): Implements foreshore tidal horizontal-shift normalization (`horizontal_shift`, `correct_offset`), ready for integration once delayed-mode `2018–2025` tide observations are populated.
- **`scripts/`, `notebooks/`, & `docs/` (Orchestration, audits, and user guides):**
  - `scripts/run_coringa_baseline.py`: Executes `--stage water_rgb` and `--stage all` across `2018–2025`, producing `data/rgb_*.png`, `data/water_masks/water_*.tif`, `data/water_masks/coastal_strip.tif`, `data/baseline_coringa.geojson`, `data/shorelines.geojson`, `data/transects.geojson`, `data/mangrove.csv`, `data/mangrove_patches.csv`, `report/tables/t1_study_area.csv .. t4_mangrove_yearly.csv`, `report/tables/s1_backscatter_summary.csv`, `report/tables/baseline_validation.json`, and `report/figures/f1,f3..f8.png`.
  - `scripts/run_unet_coringa.py` & `notebooks/coringa_pipeline.ipynb` (`20` cells, JSON + AST validated; unexecuted as saved): Orchestrate `--prepare-only`, `--train-eval` (also the no-flag default), and `--eval-only` stages, reprojecting `GMW v4.1.12` labels (`data/gmw_masks/gmw_*.tif`), training the 7-band `smp.Unet` (`ResNet-34`) on `2018–2024` (`data/unet_coringa_best.pt`), evaluating Baseline vs. U-Net on `2025` and `GMW v4.0` points, and exporting `data/validation_metrics.csv`, `report/tables/t5_baseline_vs_unet.csv`, `report/tables/unet_training_history.csv`, `report/tables/unet_eval_summary.json`, and `report/figures/f9,f10.png`.
  - **Audit, robustness, sensitivity & preparation scripts (`scripts/` & `docs/`):** `rate_summary.py` (`t3b_rate_robust.csv` + `rate_outlier`), `check_transect_orientation.py`, `inspect_outliers.py` (`t3c_outlier_causes.csv`, `t3c_cause_summary.csv`, `f_outlier_*.png`), `otsu_sensitivity.py` (`t_otsu_sensitivity.csv`), `tune_mangrove_baseline.py` (`t_baseline_tuned.csv`), `run_unet_spatial.py` (`unet_spatial_holdout.json`), `audit_gmw_sample.py` (`gmw_visual_audit.csv`, `f12_gmw_visual_audit.png`), `prepare_digitising_and_tide_inputs.py` (`t_acquisition_times.csv` + local digitising kit), and `eval_reference_shorelines.py`, documented in `docs/digitising_guide.md` and `docs/tide_data_guide.md`.
- **`data/` (Source archive & generated deliverables):** Holds git-ignored source datasets under `data/coringa_sources/` alongside generated outputs (`transects.geojson`, `shorelines.geojson`, `mangrove.csv`, `mangrove_patches.csv`, `validation_metrics.csv`, `water_masks/`, `rgb_*.png`, `unet_coringa_best.pt`, git-ignored `digitising_kit/`).
- **`tests/` (`tests/test_core.py` and `tests/test_tide.py`; `26` tests pass):** Contains unit and regression tests verifying nodata contour handling, geographic CRS rejection, explicit CRS requirement in `metrics.py`, mutually valid `compare_masks` accounting, pooled Otsu thresholding, GEE `--aoi expanded`/`--include-scl2`/`--project` & export guards, 8-band U-Net loading, binary evaluation, US-foot CRS metre scaling, tidal offset normalization, and dashboard `AppTest` + tooltip template-literal sanitization checks (isolating mock fallback with a temporary `CEMT_DATA_DIR`, validating `Segment` / `Hide rate outliers` filtering and `Median Rate` KPIs, and testing unprojected GeoJSON rejection).
- **`dashboard/` & `.streamlit/`:** Houses the four-module Streamlit application (`app.py`, `data_loader.py`, `map_view.py`, `charts.py`) and coastal light theme (`config.toml`).

### 6.3 Interactive Dashboard (`dashboard/`)

`dashboard/app.py` separates data validation/caching (`data_loader.py`), Folium/DualMap rendering (`map_view.py`), and Plotly charting (`charts.py`), reading real pipeline files from `data/` (or `$CEMT_DATA_DIR`). Core files (`transects.geojson`, `mangrove.csv`) fall back to clearly labeled seeded `MOCK` data with warning/error banners if missing or malformed, whereas optional `validation_metrics.csv` and `mangrove_patches.csv` return `None` when absent so accuracy metrics are never fabricated. Unprojected UTM GeoJSON lacking CRS metadata is rejected cleanly with an explicit bounds check.

**Dashboard controls and views (one-line specification per control):**
- **Sidebar `Year` (`select_slider`):** Filters undated/year-matched transects and updates the active yearly KPI metric card across non-contiguous or contiguous dataset years.
- **Sidebar `Before` / `After` (`selectbox`):** Selects the two comparison years used for area/NDVI delta cards, shoreline overlay colors, and `DualMap` panes.
- **Sidebar `Erosion hotspot threshold (m/yr)` (`slider`, `-5.0` to `0.0`):** Flags all transects with rate $\le$ threshold as erosion hotspots in KPIs and expandable hotspot tables.
- **Sidebar `Hide rate outliers` (`checkbox`) & `Segment` (`selectbox`):** Excludes the `63` flagged `rate_outlier` transects (`dashed` tooltips with `[OUTLIER]` badge when visible) and/or filters to a single coastal segment across the Tab 1 map, rate histogram, hotspot tables, and Tab 4 CSV/GeoJSON exports while preserving headline `Median Rate` (`-9.03 m/yr`), `Mean Rate` (`-13.10 m/yr`, delta `excl. 63 outliers: -9.96 m/yr`), and `Hotspots` (`882 / 1214`) cards.
- **Sidebar `Data Sources` panel:** Displays active directory (`data/` or `$CEMT_DATA_DIR`) and real/mock/pending status with feature or row counts for all 5 datasets.
- **Tab 1 — `Erosion & Shorelines`:** Interactive Folium map (`Esri.WorldImagery` + `OpenStreetMap`, `MiniMap`, `Fullscreen`, rate colormap with gray `NaN` handling, `LayerControl`, dashed outlier transects), Plotly rate histogram, summary stats (`Min/Median/Max/Outliers/Mean excl. outliers`), and top eroding/accreting tables.
- **Tab 2 — `Before / After Comparison`:** Synchronized horizontal `folium.plugins.DualMap` (amber dashed `Before` shoreline vs. cyan solid `After` shoreline via `st.iframe`) paired with area and mean-NDVI delta metric cards.
- **Tab 3 — `Mangrove Health`:** Plotly bar chart of annual mangrove extent (`ha`), relative loss/gain/net-change chart, mean NDVI trendline (`>= 3` years), and per-patch NDVI health trajectories/table.
- **Tab 4 — `Validation & Exports`:** Displays real `validation_metrics.csv` (or explicit pending notice), filtered transect preview matching the active `Segment`/`Hide rate outliers`/`Year` controls, and CSV/GeoJSON download buttons (`Transects CSV`, `Transects GeoJSON`, `Mangrove CSV`).

![CEMT Coringa interactive Streamlit dashboard](figures/f11_dashboard.png)  
*Figure F11: Live Streamlit + Folium + Plotly dashboard rendered on real `2018–2025` `data/` outputs (`Active Data Mode: Real`), showing sidebar controls (`Year = 2025`, `Before = 2018`, `After = 2025`, threshold `-1.00 m/yr`, `Hide rate outliers`, `Segment = All segments`), six KPI cards (`29,155.8 ha`, `+751.0 ha` rounded from `+751.05 ha`, `Median Rate = -9.03 m/yr`, `Mean Rate = -13.10 m/yr` with `excl. 63 outliers: -9.96 m/yr`, `882 / 1214` hotspots), interactive Folium erosion map with `Esri.WorldImagery`, and transect rate distribution histogram. Refreshed via headless Playwright (`1760×1380 @ 2×`) because Chrome DevTools remote debugging was unavailable in the sandbox.*

### 6.4 How to Run

Detailed installation and data-schema instructions live in [README.md](../README.md). Minimal commands in `.venv`:

```bash
# 1. Verify unit tests (note: test_dashboard_mock_and_real_pipeline isolates mock fallback via temp CEMT_DATA_DIR)
.venv/bin/python -m unittest discover -s tests -v

# 2. Run the full 2018-2025 Coringa index & DSAS baseline pipeline
.venv/bin/python scripts/run_coringa_baseline.py --stage all

# 3. Train & evaluate 7-band U-Net vs. Index Baseline (or pass --eval-only with existing checkpoint)
.venv/bin/python scripts/run_unet_coringa.py --train-eval

# 4. Launch the interactive dashboard (reads data/ or $CEMT_DATA_DIR)
.venv/bin/streamlit run dashboard/app.py
```

---

## 7. Results and Discussion

All experimental outputs in Sections `7.1`–`7.6` (Figures `F1`, `F3–F10`; Tables `T1–T5`, `s1_backscatter_summary.csv`, `baseline_validation.json`, `unet_training_history.csv`, `unet_eval_summary.json`, and `data/validation_metrics.csv`) come directly from executing `scripts/run_coringa_baseline.py` and `scripts/run_unet_coringa.py` on real `2018–2025` Coringa datasets.

### 7.1 Composites and Water Masks (`F3`, `F4`)

All eight dry-season Sentinel-2 L2A cutouts (`2018–2025`) achieved near-cloud-free coverage across the `1,533.37 km²` expanded AOI (`99.425%–99.987%` valid pixels under `SCL in {2, 4, 5, 6, 7}`; scene cloud cover `0.0056%–0.5713%`; **Figure F3**). Visual inspection of the stretched RGB composites confirms clear delineation of Kakinada Bay, Hope Island spit, mangrove canopies in Coringa Wildlife Sanctuary and southern Reserve Forests, aquaculture ponds on the western margin, and turbid sediment plumes issuing from the Gautami and Nilarevu distributaries. Minor residual cloud/shadow spots appear centrally in `2019-03-17` (black masked patches), while late-March acquisitions (`2020-03-26` and `2024-03-30`) exhibit offshore sun-glint sheen along the eastern Bay of Bengal swath.

![Annual dry-season Sentinel-2 L2A RGB composites 2018-2025](figures/f3_rgb_grid.png)  
*Figure F3: Annual dry-season (`Jan–Apr`) Sentinel-2 L2A RGB composites (`B4/B3/B2`) across the expanded Coringa / Godavari delta AOI from `2018` (`PB 02.12`) to `2025` (`PB 05.11`).*

Pooling valid `MNDWI` histograms across all eight years produced a global Otsu water threshold of **`0.081790`** (**Figure F4**). Mapped water area spanned `61,028.34 ha` (`2020`) to `84,301.19 ha` (`2022`), averaging `71,960.71 ha` across the 8-year sequence (`2018: 72,370.53 ha`; `2019: 69,557.63 ha`; `2021: 74,173.28 ha`; `2023: 74,495.24 ha`; `2024: 61,911.27 ha`; `2025: 77,848.22 ha`). Two physically distinct behaviors explain the inter-annual water range:
1. **Sun-glint dropouts in late March (`2020`, `2024`):** Elevated specular water reflectance lowers `MNDWI` below `0.081790` offshore, fragmenting open ocean into false land speckles. Against `ESA WorldCover 2020` (`Class 80 = Water`, `69,988.96 ha`), pooled Otsu achieves `water IoU = 0.7688` (`F1 = 0.8693`, `OA = 0.8901`), whereas a scene-specific `2020` Otsu threshold (`-0.1184`) recovers `water IoU = 0.8770` (`F1 = 0.9345`, `OA = 0.9383`). Conversely, in glint-free `2021`, the pooled `0.081790` threshold agrees closely with per-year Otsu (`0.0778`) and achieves **`water IoU = 0.8972`**, **`F1 = 0.9458`**, and **`OA = 0.9492`** against `WorldCover 2021` (`72,010.24 ha`).
2. **Winter aquaculture flooding (`2022`):** The early-season `2022-01-30` acquisition captures flooded western aquaculture ponds and wet fields (`84,301.19 ha` total water), illustrating seasonal hydrologic sensitivity even inside the `Jan–Apr` dry window.

![Pooled Otsu MNDWI water masks 2018-2025](figures/f4_water_masks.png)  
*Figure F4: Annual water masks (`2018–2025`) generated at the pooled Otsu `MNDWI` threshold (`0.081790`). Offshore sun-glint speckling is visible in late-March `2020` and `2024`, whereas `2022-01-30` captures heightened winter pond inundation.*

### 7.2 Shoreline Change and Hotspots (`F5`, `F6`, `T3`)

Shoreline contours extracted after ocean connected-component cleanup reveal coherent multi-year geomorphic evolution across Kakinada Bay, Hope Island spit, and the Gautami–Nilarevu delta front (**Figure F5**), while retaining a small detached `2020` offshore sun-glint contour artifact south of Gautami mouth and two smaller `2024` offshore sun-glint contours (`NE` around UTM `[645530, 1880400]` of length `8,344 m` and `SE` around `[646230, 1824585]` of length `15,928 m`, `SHORELINE_MIN_LEN_M = 1,500 m`). Across `1,236` shore-normal transects cast at `100 m` spacing along the `123.40 km` 4-segment `EPSG:32644` baseline, `1,214` (`98.2%`) yielded valid rates (`852` intersecting all 8 annual shorelines; **Figure F6**, **Table T3**).

![Multi-year Sentinel-2 MNDWI shoreline evolution 2018-2025](figures/f5_shorelines_overlay.png)  
*Figure F5: Annual `MNDWI` shorelines (`2018` indigo to `2025` yellow) across the full AOI (left) with inset zooms of Hope Island spit rollover (top right) and Gautami River mouth spit dynamics (bottom right).*

![Shoreline erosion hotspots and LRR histogram 2018-2025](figures/f6_erosion_hotspots.png)  
*Figure F6: Shore-normal Linear Regression Rate (`LRR`, `m yr⁻¹`) along `1,236` transects (`EPSG:32644`, left) and rate distribution (`n = 1,214` valid transects, right; median `-9.03 m yr⁻¹`, mean `-13.10 m yr⁻¹`, clipped at `[-60, +40]` for visualization).*

#### Table T3: Shoreline Change Rates by Coastal Segment (`2018–2025`, `report/tables/t3_shoreline_rates.csv`)

| Coastal Segment | Length (`km`) | Transects (Valid / 8-yr) | Mean EPR (`m yr⁻¹`) | Median EPR (`m yr⁻¹`) | Mean LRR (`m yr⁻¹`) | Median LRR (`m yr⁻¹`) | LRR `p05–p95` (`m yr⁻¹`) | Eroding (`%`) | Hotspots `<= -2 m/yr` (`%`) | Mean OSM MAE / RMSE (`m`) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `gautami_outer` | `56.19` | `562` (`543` / `311`) | `-19.893` | `-10.685` | `-19.916` | `-14.094` | `-91.490` to `+20.997` | `80.48%` | `76.98%` | `226.34` / `328.72` |
| `coringa_kakinada_bay` | `34.22` | `343` (`340` / `302`) | `-8.511` | `-6.037` | `-7.664` | `-6.165` | `-33.055` to `+6.362` | `77.35%` | `69.12%` | `79.44` / `133.74` |
| `hope_island_outer` | `16.15` | `162` (`162` / `95`) | `-24.234` | `-23.014` | `-30.526` | `-36.395` | `-61.960` to `+3.785` | `88.89%` | `82.72%` | `142.11` / `189.24` |
| `hope_island_bay` | `16.84` | `169` (`169` / `144`) | `+9.138` | `+8.090` | `+14.590` | `+12.114` | `-24.982` to `+59.723` | `43.79%` | `42.60%` | `130.04` / `173.97` |
| **Overall** | **`123.40`** | **`1,236` (`1,214` / `852`)** | **`-13.243`** | **`-7.498`** | **`-13.097`** | **`-9.030`** | **`-62.099` to `+34.937`** | **`75.62%`** | **`70.76%`** | **`157.78` / `249.23`** |

**Key spatial patterns in `Table T3`:**
- **Reliability caveat:** the overall mean `LRR` (`-13.10 m yr⁻¹`) rests on single-scene annual shorelines (one cleanest Jan–Apr acquisition per year between `04:56:51` and `05:00:29 UTC`, i.e., `10:26:51–10:30:29 IST`, `report/tables/t_acquisition_times.csv`, with `tide_m` awaiting delayed-mode INCOIS gauge records per `docs/tide_data_guide.md`), a `~1.85 m` tide range (`~77 m` horizontal shift on `<= 1°` tidal flats), and `~190–290 m` disagreement with the static OSM coastline. Rates are therefore indicative, not validated, until `3–5` hand-digitised reference shorelines are evaluated with `src/metrics.py` (supported by the local 8-chip kit in `docs/digitising_guide.md`).
- **Robustness (table `t3b_rate_robust.csv`):** `63` of `1,214` transects (`18` Kakinada Bay, `45` Gautami outer) are flagged as outliers (|rate| > `100 m/yr` or robust z > `3.5` within segment), most likely creek-channel intersection jumps. The overall mean `-13.10 m/yr` becomes `-9.96 m/yr` without them (median `-9.03`, 10 % trimmed mean `-11.92`); per segment the medians are `-6.2` (Kakinada Bay), `-14.1` (Gautami outer), `+12.1` (Hope Island bay) and `-36.4 m/yr` (Hope Island outer). Report the median as the headline figure. A heuristic cause screen (`scripts/inspect_outliers.py`, tables `t3c_outlier_causes.csv` and `t3c_cause_summary.csv`, [outlier spatial map](figures/f_outlier_causes_map.png), [water-mask profiles](figures/f_outlier_mask_profiles.png), [offset series](figures/f_outlier_offsets.png)) assigns the `63` outliers to: unexplained single-year jump of >= `50 m` (`34`, labelled mask noise; could be real change or tide, illustrated by `T27`/`T78`/`T79`), spit or narrow island (`11`, e.g. `T144`/`T264`/`T409`), unknown (`11`, incl. `2`-year series `T208`/`T222`), tidal inlet or river mouth (`6`, e.g. `T72`/`T80`/`T81`), real rapid change (`1`, `T414`), cloud or mask gap (`0`). The screen is automated, not visually verified on the ground. Removing all `63` moves the median only from `-9.03` to `-8.41 m/yr` (range over single-cause removals `-8.74` to `-9.00`), while the mean moves from `-13.10` to `-9.96`. **Water-threshold sensitivity** (`scripts/otsu_sensitivity.py`, `t_otsu_sensitivity.csv`): per-year Otsu thresholds are unstable (`-0.141` to `+0.238`, e.g. `2021` = `0.0778`), so the pooled `0.0818` is kept; under per-year thresholds the median becomes `-8.85` and the mean `-12.12 m/yr`, but `916` of `1,213` valid matched transects (`1,236` total) change by more than `0.5 m/yr` (median absolute change `1.31`, max `120.5` in `gautami_outer`), so individual transect rates are threshold-sensitive. Transect orientation was checked with `scripts/check_transect_orientation.py` (water fraction on the `+` vs `-` side): `+offset` is seaward in `90 %` (Kakinada Bay) and `93 %` (Gautami outer) of transects; on the two thin Hope Island spit segments `65–71 %`, since both sides are water, but the mean difference is still positive, so no baseline is flipped.
- **Overall net retreat:** `75.62%` of valid transects show negative `LRR` (`70.76% <= -2.0 m yr⁻¹`), with an overall median `LRR` of **`-9.030 m yr⁻¹`** (mean `-13.097 m yr⁻¹`) and median `EPR` of **`-7.498 m yr⁻¹`** (mean `-13.243 m yr⁻¹`). Close agreement between overall mean `EPR` (`-13.243`) and mean `LRR` (`-13.097`) indicates persistent multi-year trends rather than single-year outliers, while `LRR` dampens single-year tidal variance along individual transects (`hope_island_outer` median `LRR -36.395` vs `EPR -23.014 m yr⁻¹`).
- **Hope Island spit rollover:** Outer Bay of Bengal transects (`hope_island_outer`) suffer the fastest sustained retreat (**median `LRR = -36.395 m yr⁻¹`**, `88.89%` eroding), whereas sheltered bay transects (`hope_island_bay`) advance westward into Kakinada Bay (**median `LRR = +12.114 m yr⁻¹`**, `p95 = +59.723 m yr⁻¹`). Physically, wave-driven overwash is rolling the barrier spit landward into Kakinada Bay, directly corroborating NCCR (`1990–2022`) hotspot mapping along eastern/western Hope Island (`52.99%` Kakinada district erosion [19]) and Vaila & Ilango's (`1972–2022`) peak erosion magnitudes (`-31.27 m yr⁻¹ LRR` [26]).
- **Gautami outer coast & inlet outliers:** `gautami_outer` exhibits median retreat of **`-14.094 m yr⁻¹`** (`80.48%` eroding), with extreme localized inlet-mouth rates (`transect 222`: `-351.37 m yr⁻¹` across `n = 2` years; `transect 551`: `+239.34 m yr⁻¹` across `n = 7` years) caused by sudden bar breaching and distributary-mouth channel switching near `baseline_dist = 21–24 km` and `55 km`.

### 7.3 Mangrove Area, Health, and Sentinel-1 Backscatter (`F7`, `F8`, `T4`)

Within the `6,000 m` OSM coastal strip, the spectral index baseline (`NDVI >= 0.35`) mapped **`28,404.73 ha`** in `2018` and **`29,155.78 ha`** in `2025` (`+751.05 ha` net change, peaking at `30,423.99 ha` in `2022`; **Figure F7**, **Table T4**). **Caveat:** this mask over-predicts mangrove by `~9,250 ha` vs. `GMW`, so the `+751.05 ha` change and the mean-`NDVI` decline (`0.753 → 0.680`) describe the `NDVI >= 0.35` mask (including cropland and aquaculture-bund scrub), not mangrove alone; use `GMW` (`+1,003.64 ha`) and U-Net areas for mangrove extent. Net change computed on a mask valid in both years is `+789.98 ha` (pairwise-valid accounting gave `+757.85 ha`); the `29,155.78 ha` headline area is unchanged. Tuning the baseline (NDMI floor, distance-to-water cap, cleaning) is implemented as `extract_mangrove_mask_tuned` in `src/mangrove.py` and was tuned on 2018-2024 only (384 configs, `scripts/tune_mangrove_baseline.py`, table `t_baseline_tuned.csv`). The pick (`NDVI >= 0.50`, `NDMI >= 0.20`, distance to water `<= 2,000 m`, one opening pass, minimum patch `100 px`) scored mean 2018-2024 IoU `0.7558` against GMW (optimistic: selected from 384 configs, years are correlated, GMW is a model product, not ground truth). Scored once on held-out `2025`, it gives IoU `0.7738`, F1 `0.8725`, `20,295 ha` (`+2%` vs GMW `19,906 ha`), against IoU `0.5665`, F1 `0.7233`, `29,007 ha` (`+46%`) for the default `NDVI >= 0.35`. The tuning run pooled its water threshold over 2018-2024 (`0.0584`), not the headline `0.0818`. The headline `29,155.78 ha` and the `src/mangrove.py` defaults are unchanged; the tuned mask is a sensitivity result. Over the same footprint, `GMW v4.1.12` increased steadily from `18,902.18 ha` (`2018`) to `19,905.82 ha` (`2025`, `+1,003.64 ha`), and `ESA WorldCover Class 95` recorded `20,869.86 ha` (`2020`) and `20,967.83 ha` (`2021`), closely matching FSI ISFR `2023`'s `19,140 ha` Godavari delta core (`Kakinada + Konaseema + Yanam` [27]).

![Mangrove extent comparison, annual turnover, and Sentinel-1 backscatter 2018-2025](figures/f7_mangrove_area.png)  
*Figure F7: Annual mangrove area comparison between the `6 km` index baseline, `GMW v4.1.12`, and `ESA WorldCover` (left), baseline loss/gain/net change (middle), and `2018–2025` Sentinel-1 RTC `VV`/`VH` backscatter (`dB`, mean ± 1 SD) by class (right).*

#### Table T4: Annual Mangrove Area, Turnover, NDVI, and GMW Agreement (`2018–2025`, `report/tables/t4_mangrove_yearly.csv`)

| Year | Baseline Area (`ha`) | Loss (`ha`) | Gain (`ha`) | Net Change (`ha`) | Mean `NDVI` | `GMW v4.1.12` (`ha`) | Baseline vs. GMW `IoU` | Baseline vs. GMW `F1` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2018` | `28,404.73` | — | — | — | `0.753` | `18,902.18` | `0.5752` | `0.7303` |
| `2019` | `28,786.32` | `1,239.50` | `1,703.15` | `+463.65` | `0.700` | `18,917.49` | `0.5673` | `0.7240` |
| `2020` | `28,896.21` | `1,562.36` | `1,588.20` | `+25.84` | `0.758` | `19,269.09` | `0.5725` | `0.7281` |
| `2021` | `29,845.01` | `1,581.40` | `2,527.71` | `+946.31` | `0.733` | `19,559.14` | `0.5607` | `0.7185` |
| `2022` | `30,423.99` | `2,071.33` | `2,641.48` | `+570.15` | `0.764` | `19,697.22` | `0.5560` | `0.7147` |
| `2023` | `28,942.95` | `3,094.76` | `1,614.25` | `-1,480.51` | `0.657` | `19,753.57` | `0.5809` | `0.7349` |
| `2024` | `30,134.23` | `870.63` | `2,073.34` | `+1,202.71` | `0.735` | `19,824.00` | `0.5619` | `0.7195` |
| `2025` | `29,155.78` | `2,009.17` | `1,036.87` | `-972.30` | `0.680` | `19,905.82` | `0.5677` | `0.7242` |

**Why the index baseline exceeds GMW (`~29,156 ha` vs. `19,906 ha`):** Against `GMW v4.1.12` in `2025` (`baseline_validation.json`), the index baseline exhibits high recall (`0.8925`) but moderate precision (`0.6094`; `IoU = 0.5677`, `F1 = 0.7242`, `FP = 1,138,966` px, `FN = 213,970` px). A similar pattern holds against `ESA WorldCover 2020` (`precision = 0.6456`, `recall = 0.8939`, `IoU = 0.5996`, `F1 = 0.7497`) and `2021` (`IoU = 0.5816`, `F1 = 0.7354`). Because `NDVI >= 0.35` inside a `6,000 m` buffer detects *all* healthy terrestrial vegetation near tidal creeks—including aquaculture embankment scrub, coastal Casuarina plantations, and irrigated winter crops—it over-predicts mangrove extent by `~9,250–10,700 ha` relative to `GMW`/`WorldCover`. Meanwhile, across the `958` human-interpreted `GMW v4.0` accuracy points falling inside the S2 grid (`454` Mangrove, `504` Other), the baseline scores **`OA = 0.8757, F1 = 0.8646, IoU = 0.7615`** in `2020` and **`OA = 0.8674, F1 = 0.8558, IoU = 0.7480`** in `2025` because those validation points focus on mangrove-vs-adjacent transitions rather than inland cropland.

**Per-patch NDVI health (`F8`) & Sentinel-1 SAR (`s1_backscatter_summary.csv`):** Connected-component tracking identified `127` patches `>= 1.0 ha` (`1,016` patch-year rows; **Figure F8**). The dominant core Coringa Reserve Forest patch (`Patch 1`) grew from `11,939.82 ha` (`2018`) to `12,763.67 ha` (`2025`, mean `NDVI = 0.707`, slope `-0.0089 yr⁻¹`), while southern delta patches (`Patch 64`: `4,455.89 → 4,326.98 ha`, mean `NDVI = 0.803`; `Patch 91`: `3,200.40 → 2,876.01 ha`, mean `NDVI = 0.751`) stayed densely vegetated. Across all `127` patches, annual NDVI slopes remained near zero (`median = +0.0015 yr⁻¹`, `mean = +0.0019 yr⁻¹`, range `-0.1992` to `+0.0747 yr⁻¹`), with coherent scene-wide dips in `2019`, `2023`, and `2025` (`mean NDVI 0.657–0.700`) vs. greener `2020` and `2022` (`0.758–0.764`).

Pooled `2018–2025` Sentinel-1 RTC backscatter (`s1_backscatter_summary.csv`) cleanly separates open water from vegetated surfaces: `water` averages **`-19.39 dB` (`VV`) / `-24.69 dB` (`VH`)**, `other_land` averages **`-10.44 dB` (`VV`) / `-16.91 dB` (`VH`)**, `mangrove_baseline` averages **`-8.18 dB` (`VV`) / `-13.99 dB` (`VH`)**, and pure `mangrove_gmw` exhibits the strongest volume/double-bounce return at **`-7.55 dB` (`VV`) / `-13.27 dB` (`VH`)** (`+2.89 dB` `VV` and `+3.64 dB` `VH` separation above `other_land`), explaining why SAR fusion can help resolve non-mangrove vegetation confusion.

![Mangrove canopy NDVI health and per-patch trends 2018-2025](figures/f8_ndvi_patch_health.png)  
*Figure F8: Spatial distribution of `127` mangrove patches (`>= 1.0 ha`) sized by area and colored by `2018–2025` NDVI slope (left), and annual mean NDVI trajectories for the overall baseline mask and top 6 largest patches (right).*

### 7.4 Baseline vs. U-Net Performance (`F9`, `F10`, `T5`)

Training the 7-band `smp.Unet` (`ResNet-34`, `imagenet` encoder weights cached offline, `DiceLoss`, `AdamW` `lr = 5e-4`) on `1,254` patches from `2018–2024` converged rapidly on Apple `mps` (`report/tables/unet_training_history.csv`): training Dice loss dropped from `0.2150` (Epoch `1`, validation loss `0.2303`, validation mangrove `IoU = 0.5379`) to `0.0684` at Epoch `5` (`val_loss = 0.0801`, `val_mng_IoU = 0.9351`), peaking at **Epoch `9`** (`train_loss = 0.0499`, **`val_loss = 0.0677`**, **`val_mean_IoU = 0.9601`**, **`val_mng_IoU = 0.9477`**) before mild late-epoch overfitting by Epoch `16` (`train_loss = 0.0384`, `val_loss = 0.0762`, `val_mng_IoU = 0.9320`). Full-scene inference (`945` tiles over `5,774 × 2,704` px) executed in `17.0 s` using the Epoch `9` best checkpoint (`data/unet_coringa_best.pt`).

Across the held-out `2025` test scene (`15,605,772` valid pixels; **Table T5**, **Figures F9–F10**), U-Net substantially outperformed the index baseline on mangrove and non-mangrove land separation:
- **Mangrove segmentation (`Class 2`, `1,990,582` px / `19,905.82 ha` GMW):** U-Net achieved **`IoU = 0.9483`**, **`F1 = 0.9735`**, **`Precision = 0.9628`**, and **`Recall = 0.9843`** (total predicted extent `20,351.25 ha`, within `+2.2%` of GMW `19,905.82 ha`), improving `+0.3806 IoU` and `+0.2492 F1` over the index baseline (`IoU = 0.5677`, `F1 = 0.7242`, `Precision = 0.6094`, `29,155.78 ha`). Mangrove false positives fell by `15×` from `1,138,966` px to `75,698` px (`1.1%` of `Other` reference pixels vs. `19.3%` in the baseline).
- **Validity caveat (label reproduction & persistence):** the U-Net is trained on `GMW v4.1.12` labels for `2018–2024` and evaluated on `2025` over the same spatial footprint, with `GMW v4.1.12` `2025` as reference. The held-out year tests temporal generalisation only (see the spatial-holdout test below), and the score reflects how well the network reproduces `GMW`, including its `~30 m` smoothing (`Figure F12`, `Appendix D.2`), rather than independent accuracy against field truth. The `958` `GMW v4.0` points are human-interpreted but belong to the same product family, so they are semi-independent. A persistence baseline (copying the `2024` `GMW` mask as the `2025` prediction), recomputed on the identical `15,605,772`-px `2025` valid mask (`unet_spatial_holdout.json`), scores `IoU = 0.9940` (`0.993989`, `TP = 1,980,716`, `FP = 2,112`, `FN = 9,866`), higher than the U-Net's `0.9483`, so the U-Net does not beat simply carrying the previous label forward; treat `IoU = 0.9483` as a label-consistency score, not evidence of added skill. A spatial-holdout test (train on `2018–2024` with image rows `3608–5052`, containing `5,525.56 ha` / `552,556` px of `2025` `GMW` mangrove, masked out plus a `256 px` label buffer; test on `2025` inside that `3,902,596`-px valid block) gives `IoU = 0.9072` for the U-Net, against `0.9321` for the temporal-holdout model on the same block and `0.9929` for persistence (`TP = 548,965`, `FP = 336`, `FN = 3,591`). The spatial gap is small (`-0.025`) and mostly extra false positives, so the model transfers across the delta, but it still does not beat persistence. Single block, single seed, `12` epochs; the buffer limits but does not remove edge leakage (`report/tables/unet_spatial_holdout.json`).
- **Overall 3-class accuracy:** U-Net reached **`mean IoU = 0.9603`**, **`macro F1 = 0.9797`**, and **`OA = 0.9821`** vs. **`mean IoU = 0.7820`**, **`macro F1 = 0.8668`**, and **`OA = 0.9133`** for the index baseline. Note transparently that the `water` (`Class 1`) reference mask in the 3-class label stack is itself the pooled Otsu `water_2025.tif` pseudo-label; hence the index baseline trivially achieves `IoU = 0.9926` (`1.0000` recall against its own water mask, with the `57,654` pixels where `water_2025 == 1` overlaps `GMW v4.1.12 == 1` assigned to mangrove `Class 2` in `build_label_mask` while `extract_mangrove_mask` masks out `water_2025` so the baseline predicts water `Class 1`), whereas U-Net generalizes to `IoU = 0.9742` (`F1 = 0.9869`) without explicit thresholding at inference time.
- **Semi-independent `GMW v4.0` accuracy points (`958` in-grid pts: `454` Mangrove, `504` Other):** On human-interpreted reference points never used in patch construction, U-Net raised **`OA` from `0.8674` to `0.9749`**, **`mean IoU` from `0.7647` to `0.9510`**, and **`Mangrove F1` from `0.8558` to `0.9735`** (`IoU = 0.9483`, `Precision = 0.9778`, `Recall = 0.9692`), cutting errors from `127` (`50` FP, `77` FN) down to `24` (`10` FP, `14` FN; **Figure F10**).

![Held-out 2025 qualitative comparison of U-Net vs Index Baseline](figures/f9_unet_vs_label.png)  
*Figure F9: Held-out `2025` qualitative comparison (`B4/B3/B2` RGB, `GMW v4.1.12 + Otsu` reference, Index Baseline, and trained U-Net) across three diagnostic subregions: (top) Coringa creek core (`U-Net IoU = 0.987` vs. `0.947`), (middle) Hope Island spit (`0.954` vs. `0.940`), and (bottom) inland aquaculture margin (`rows 2012–2524, cols 768–1280`, `U-Net IoU = 0.939` vs. `0.406`), where `63,180` of `63,585` baseline `FN` pixels (`99.4%` of Crop C misses; `57.8%` of Crop C's `109,276` GMW pixels) are clipped outside the `6 km` coastal strip vs. only `3,251` `FP` pixels (`32.51 ha`) inside it.*

![Confusion matrices for Index Baseline vs U-Net](figures/f10_confusion_matrix.png)  
*Figure F10: Row-normalized confusion matrices for the Index Baseline (left) and trained U-Net (right) on held-out `2025` 3-class pixels (`n = 15.61M`, top) and semi-independent `GMW v4.0` accuracy points (`n = 958`, bottom).*

#### Table T5: Baseline vs. U-Net Quantitative Evaluation (`2025` Held-Out & `GMW v4.0` Points, `report/tables/t5_baseline_vs_unet.csv`)

| Evaluation Set | Scope / Class | Metric | Index Baseline | Trained U-Net | Delta (`U-Net − Base`) | Support |
|---|---|---|---:|---:|---:|---:|
| Held-out `2025` (3-class) | `other` (`0`) | `IoU` / `F1` | `0.7857` / `0.8800` | **`0.9584` / `0.9787`** | `+0.1727` / `+0.0988` | `5,888,022` px |
| Held-out `2025` (3-class) | `water` (`1`, Otsu ref.) | `IoU` / `F1` | **`0.9926` / `0.9963`** | `0.9742` / `0.9869` | `-0.0184` / `-0.0093` | `7,727,168` px |
| Held-out `2025` (3-class) | `mangrove` (`2`, GMW ref.) | `IoU` / `F1` | `0.5677` / `0.7242` | **`0.9483` / `0.9735`** | **`+0.3806` / `+0.2492`** | `1,990,582` px |
| Held-out `2025` (3-class) | `mangrove` (`2`) | `Precision` / `Recall` | `0.6094` / `0.8925` | **`0.9628` / `0.9843`** | `+0.3535` / `+0.0918` | `1,990,582` px |
| Held-out `2025` (3-class) | `all_classes` | `Mean IoU` / `Macro F1` / `OA` | `0.7820` / `0.8668` / `0.9133` | **`0.9603` / `0.9797` / `0.9821`** | `+0.1783` / `+0.1129` / `+0.0688` | `15,605,772` px |
| `GMW v4.0` Acc. Pts (`2025`) | `mangrove` | `IoU` / `F1` | `0.7480` / `0.8558` | **`0.9483` / `0.9735`** | `+0.2003` / `+0.1176` | `454` pts |
| `GMW v4.0` Acc. Pts (`2025`) | `all_classes` | `Mean IoU` / `Macro F1` / `OA` | `0.7647` / `0.8666` / `0.8674` | **`0.9510` / `0.9749` / `0.9749`** | `+0.1863` / `+0.1083` / `+0.1075` | `958` pts |
| `2025` Shoreline (`1 km` OSM corridor) | `shoreline` | `MAE` / `RMSE` / `Med` (`m`) | `269.78` / `390.35` / `165.77` | **`237.67` / `353.01` / `144.28`** | `-32.10` / `-37.34` / `-21.49` | `5,455` OSM (`9,251` / `7,077` pred) |
| `2025` Shoreline (DSAS transects) | `shoreline_transects` | `MAE` / `RMSE` / `Bias` (`m`) | `194.14` / `293.48` / `-99.07` | **`193.52` / `288.11`** / `-100.52` | `-0.62` / `-5.37` / `-1.45` | `1,109–1,113` tr. |
| `2025` U-Net vs. Otsu Shoreline | `shoreline` / `transects` | `MAE` (`m`) | `0.00` (reference) | `35.99` (corridor) / `16.02` (tr.) | — | `7,077` U-Net pts / `1,106` tr. |
| `2025` Mangrove Area (`GMW = 19,905.82`) | `mangrove_ha` | Area (`ha`) | `29,155.78` (`+46.5%`) | **`20,351.25` (`+2.2%`)** | `-8,804.53` ha | `1,990,582` px |

*Note on persistence & spatial holdout (`report/tables/unet_spatial_holdout.json`):* On the `15,605,772`-px held-out `2025` valid mask, carrying `GMW 2024` forward scores `IoU = 0.9940` (`0.993989`, higher than U-Net `0.9483`); on the `3,902,596`-px spatial-holdout block (`rows 3608–5052`, `5,525.56 ha` GMW), spatial-holdout U-Net scores `IoU = 0.9072` vs. temporal same-block U-Net `0.9321` and block persistence `0.9929`.

### 7.5 Error Analysis: Shoreline Uncertainty, Tides, and Label Noise

1. **Shoreline positional error vs. OSM coastline (`baseline_validation.json` & `unet_eval_summary.json`):** Measured along the `1,176` (`2018`) and `1,113` (`2025`) matched coastal baseline transects (`shoreline_transect_vs_osm`), pooled discrepancy against static `OSM natural=coastline` increased from **`121.41 m` MAE (`204.97 m` RMSE)** in `2018` to **`194.14 m` MAE (`293.48 m` RMSE)** in `2025`. Segment-level bias decomposition confirms this growth reflects **real geomorphic migration since the OSM survey**: in sheltered `coringa_kakinada_bay`, MAE decreased (`109.01 m` → `49.86 m`, bias `+78.28 → +12.30 m`), whereas eroding outer shores shifted further landward (`hope_island_outer` bias `-23.04 m → -207.69 m`; `gautami_outer` bias `-2.25 m → -234.93 m`) and `hope_island_bay` migrated further westward (`+102.60 m → +150.14 m`). Inside the `1 km` OSM coastal corridor in `2025`, U-Net reduced vector shoreline discrepancy relative to the baseline from `269.78 m` MAE (`390.35 m` RMSE, `1,387.58 m` Hausdorff) to **`237.67 m` MAE (`353.01 m` RMSE, `1,311.78 m` Hausdorff)** by suppressing minor non-water edge speckles, while agreeing tightly with Otsu along DSAS transects (`16.02 m` transect MAE, `-3.14 m` bias, `n = 1,106`; `5.01 m` corridor median). Note that polygon-wide `shoreline_vs_osm` (`pred_to_ref_mae_m ~ 3.6–4.3 km`) is intentionally excluded as a coastal metric because `extract_shoreline` also traces interior estuarine channels (`Godavari`, `Gaderu`, `Coringa`) absent from OSM `natural=coastline`.
2. **Tidal and `10 m` mixed-pixel floor:** With Kakinada's `1.85 m` 30-day observed tide range (`~1.34 m` spring tide), gentle foreshores create an untide-corrected positional noise band of `~15–20 m` (`~2–3 m yr⁻¹` over 7 years). Observed segment medians (`-6.17 m yr⁻¹` inside Kakinada Bay, `-14.09 m yr⁻¹` along Gautami outer, `-36.40 m yr⁻¹` on outer Hope Island, `+12.11 m yr⁻¹` on bay-side Hope Island) exceed this noise floor by `2×` to `12×`.
3. **Sun-glint, seasonal moisture, and label granularity (`F9`):** Single-date late-March acquisitions (`2020`, `2024`) introduce ocean glint dropouts under a strict pooled threshold, while `~30 m` `GMW v4.1.12` polygons smooth out `10–20 m` interior mangrove creeks (`Figure F9`, top row). Consequently, U-Net learns `GMW`'s closed-canopy spatial prior (`0.987` patch IoU vs. GMW) while `NDVI >= 0.35` preserves narrow interior creek water networks even though GMW counts those pixels as canopy.

### 7.6 Discussion

Integrating the baseline and U-Net findings yields three core insights for Coringa / Godavari delta monitoring:
1. **Severe outer-barrier retreat alongside interior mangrove resilience:** While core reserve-forest mangroves remain extensive and show near-neutral to slightly positive canopy NDVI slopes (`median +0.0015 yr⁻¹`), the protective outer barrier of Hope Island spit (`median -36.40 m yr⁻¹`) and the Gautami–Nilarevu delta front (`median -14.09 m yr⁻¹`) are retreating rapidly, consistent with the `~3×` drop in Godavari sediment discharge [23] and NCCR's finding that `52.99%` of Kakinada's coast is eroding [19]. Hope Island's `+12.11 m yr⁻¹` bayward rollover buffers Kakinada Harbour today, but progressive spit thinning increases vulnerability to extreme cyclones.
2. **Spatial context resolves index over-prediction:** Although a `6 km` coastal-strip `NDVI >= 0.35` baseline recovers `89%` of true `GMW`/`WorldCover` mangroves (`recall 0.8925–0.8939`), it misclassifies `1,138,966` pixels (`~11,390 ha`; net over-prediction `~9,250 ha` after `~2,140 ha` of misses) of aquaculture-bund scrub and dry-season crops (`precision 0.6094`, `IoU = 0.5677`) and truncates inland mangroves beyond the `6 km` buffer (`157,193` of `213,970` scene-wide `FN` pixels = `73.5%` = `1,571.93 ha`, and `63,180` of `63,585` `FN` pixels = `99.4%` in `Figure F9` Crop C, `57.8%` of its `109,276` GMW pixels, vs. `3,251` `FP` pixels inside the strip). By ingesting `7` spectral/index bands across `256 × 256` neighbourhoods, the `smp.Unet` (`ResNet-34`) eliminates `93%` of those false positives (`precision = 0.9628`, `IoU = 0.9483`, `958`-point `OA = 0.9749`) and reconciles mapped extent (`20,351.25 ha`) closely with `GMW v4.1.12` (`19,905.82 ha`; expected, since it is trained on `GMW`), `WorldCover` (`~20,970 ha`), and `FSI ISFR 2023` (`19,140 ha` delta core).
3. **Complementary strengths of Baseline + U-Net:** Because `GMW v4.1.12` (`~30 m`) smooths fine creeks (`Figure F12`) whereas Otsu `MNDWI` (`0.081790`) + `NDVI` retains `10 m` creek edges and achieves `0.9458 F1` against `WorldCover 2021` water, pairing the transparent spectral/DSAS baseline for shoreline kinematics with U-Net (or sensitivity-tuned `NDVI/NDMI/water-distance` masks, `20,295 ha` / `IoU = 0.7738`) for mangrove/aquaculture boundary delineation gives the strongest operational accuracy at TRL-3.

---

## 8. Conclusion and Future Scope

### 8.1 Conclusion

*Read the headline numbers with three caveats: U-Net scores measure reproduction of `GMW` labels on a held-out year over the same footprint (and do not beat carrying `GMW 2024` forward as persistence: `0.9483` vs. `0.9940` valid-mask persistence full-scene, `0.9072` vs. `0.9929` on the spatial-holdout block); the `+751.05 ha` baseline mangrove gain is a mask artefact (use `GMW`/U-Net areas); shoreline rates are indicative pending hand-digitised references and tidal normalisation.* This project establishes an end-to-end, modular, and fully open-source TRL-3 workflow (`src/`, `scripts/`, `dashboard/`, `tests/`) for coupled coastal shoreline and mangrove monitoring across the Coringa Wildlife Sanctuary and Godavari delta (`2018–2025`). Across `1,214` valid `100 m` DSAS transects, `75.62%` of the monitored delta coast eroded (overall median `LRR = -9.030 m yr⁻¹`, mean `-13.097 m yr⁻¹`, or `-9.96 m yr⁻¹` excluding `63` outlier transects), driven by acute Hope Island spit rollover (`-36.395 m yr⁻¹` outer retreat vs. `+12.114 m yr⁻¹` bayward advance) and Gautami–Nilarevu outer retreat (`-14.094 m yr⁻¹`), while core mangrove stands remained resilient (`18,902.18 → 19,905.82 ha` GMW, `127` patches median `NDVI` slope `+0.0015 yr⁻¹`, Sentinel-1 `VH` separation `-13.27 dB` mangrove vs. `-24.69 dB` water). On held-out `2025` imagery, the 7-band `smp.Unet` (`ResNet-34`) achieved **`0.9483` mangrove `IoU` (`0.9735 F1`)** (`0.9072` on a `5,525.56 ha` spatial holdout vs. `0.9321` same-block temporal) and **`0.9749` accuracy across `958` semi-independent (`GMW`-family) `GMW v4.0` points**, outperforming the spectral-index baseline (`0.5677` untuned default / `0.7738` 384-config tuned mangrove `IoU`, `0.8674` point accuracy) by eliminating cropland and aquaculture-bund false positives while delivering all results through an interactive Streamlit + Folium + Plotly dashboard.

### 8.2 Future Scope (TRL-3 to TRL-5 Roadmap)

1. **Tidal-stage normalization:** Integrate delayed-mode hourly Kakinada tide observations from INCOIS OMDA (or global tidal constituents such as FES/TPXO) with local foreshore slope estimates to filter instantaneous waterline shifts on gentle `< 1°` mudflats.
2. **Multi-site transferability across Indian deltas:** Extend the `EPSG`-aware pipeline to **Bhitarkanika** (Odisha), **Sundarbans** (West Bengal), and **Pichavaram** (Tamil Nadu) to test whether pooled thresholds and `2018–2024` U-Net weights generalise across differing tidal amplitudes and sediment regimes.
3. **Sentinel-1 + Sentinel-2 feature fusion for monsoon monitoring:** Incorporate `10 m` Sentinel-1 `VV`/`VH` backscatter and `VV/VH` ratio directly as additional U-Net channels alongside optical bands so cloudy `Jun–Nov` monsoon quarters can be mapped continuously.
4. **Higher-resolution validation & field campaigns:** Digitise 3–5 multi-date reference shorelines in QGIS from Esri World Imagery Wayback (`0.31–0.50 m` `SRC_DATE`-verified WMTS releases) and pair them with DGPS shoreline checkpoints and field mangrove species/biomass plots in Coringa WLS.
5. **Automated annual refresh and cloud deployment (TRL-5):** Schedule automated yearly STAC/GEE ingestion, drift checks against FSI/GMW releases, and containerised deployment of the Streamlit dashboard for forest-department and coastal-zone planners.

---

## 9. References

*(References `[1]`–`[18]` preserved and verified via Crossref/DataCite/doi.org from [literature.md](literature.md); `[19]`–`[29]` added from verified documents, Crossref records, and metadata in `data/coringa_sources/`.)*

1. Drusch, M., Del Bello, U., Carlier, S., Colin, O., Fernandez, V., Gascon, F., Hoersch, B., Isola, C., Laberinti, P., Martimort, P., Meygret, A., Spoto, F., Sy, O., Marchese, F., & Bargellini, P. (2012). Sentinel-2: ESA's Optical High-Resolution Mission for GMES Operational Services. *Remote Sensing of Environment*, 120, 25–36. https://doi.org/10.1016/j.rse.2011.11.026
2. Torres, R., Snoeij, P., Geudtner, D., Bibby, D., Davidson, M., Attema, E., Potin, P., Rommen, B., Floury, N., Brown, M., Navas Traver, I., Deghaye, P., Duesmann, B., Rosich, B., Miranda, N., Bruno, C., L'Abbate, M., Croci, R., Pietropaolo, A., Huchler, M., & Rostan, F. (2012). GMES Sentinel-1 mission. *Remote Sensing of Environment*, 120, 9–24. https://doi.org/10.1016/j.rse.2011.05.028
3. Gorelick, N., Hancher, M., Dixon, M., Ilyushchenko, S., Thau, D., & Moore, R. (2017). Google Earth Engine: Planetary-scale geospatial analysis for everyone. *Remote Sensing of Environment*, 202, 18–27. https://doi.org/10.1016/j.rse.2017.06.031
4. McFeeters, S. K. (1996). The use of the Normalized Difference Water Index (NDWI) in the delineation of open water features. *International Journal of Remote Sensing*, 17(7), 1425–1432. https://doi.org/10.1080/01431169608948714
5. Xu, H. (2006). Modification of normalised difference water index (NDWI) to enhance open water features in remotely sensed imagery. *International Journal of Remote Sensing*, 27(14), 3025–3033. https://doi.org/10.1080/01431160600589179
6. Otsu, N. (1979). A Threshold Selection Method from Gray-Level Histograms. *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 62–66. https://doi.org/10.1109/TSMC.1979.4310076
7. Donchyts, G., Baart, F., Winsemius, H. C., Gorelick, N., Kwadijk, J., & van de Giesen, N. (2016). Earth's surface water change over the past 30 years. *Nature Climate Change*, 6(9), 810–813. https://doi.org/10.1038/nclimate3111
8. Vos, K., Splinter, K. D., Harley, M. D., Simmons, J. A., & Turner, I. L. (2019). CoastSat: A Google Earth Engine-enabled Python toolkit to extract shorelines from publicly available satellite imagery. *Environmental Modelling & Software*, 122, 104528. https://doi.org/10.1016/j.envsoft.2019.104528
9. Rostami, E., Sharifi, M. A., & Hasanlou, M. (2023). Shoreline Extraction Using Time Series of Sentinel-2 Satellite Images by Google Earth Engine Platform. *ISPRS Annals of the Photogrammetry, Remote Sensing and Spatial Information Sciences*, X-4/W1-2022, 653–659. https://doi.org/10.5194/isprs-annals-X-4-W1-2022-653-2023
10. Himmelstoss, E. A., Henderson, R. E., Kratzmann, M. G., & Farris, A. S. (2018). *Digital Shoreline Analysis System (DSAS) version 5.0 user guide*. U.S. Geological Survey Open-File Report 2018–1179. https://doi.org/10.3133/ofr20181179
11. Bunting, P., Rosenqvist, A., Lucas, R. M., Rebelo, L.-M., Hilarides, L., Thomas, N., Hardy, A., Itoh, T., Shimada, M., & Finlayson, C. M. (2018). The Global Mangrove Watch—A New 2010 Global Baseline of Mangrove Extent. *Remote Sensing*, 10(10), 1669. https://doi.org/10.3390/rs10101669
12. Bunting, P., Rosenqvist, A., Hilarides, L., Lucas, R. M., Thomas, N., Tadono, T., Worthington, T. A., Spalding, M., Murray, N. J., & Rebelo, L.-M. (2022). Global Mangrove Extent Change 1996–2020: Global Mangrove Watch Version 3.0. *Remote Sensing*, 14(15), 3657. https://doi.org/10.3390/rs14153657 *(Dataset: https://doi.org/10.5281/zenodo.6894273)*
13. Sharma, G., & Patnaik, K. V. K. R. K. (2022). Assessment of Coringa Mangrove shoreline migration using geospatial techniques. *Journal of Operational Oceanography*, 15(2), 126–135. https://doi.org/10.1080/1755876X.2020.1840245
14. Dev Roy, S., & Trivedi, S. (2023). Geospatial Assessment of Long-Term Changes (1937–2019) in Mangrove Vegetation and Shoreline Dynamics of Godavari Estuary, East Coast of India. *Journal of the Indian Society of Remote Sensing*, 51(6), 1309–1327. https://doi.org/10.1007/s12524-023-01698-w
15. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. In *Medical Image Computing and Computer-Assisted Intervention (MICCAI 2015)*, Lecture Notes in Computer Science, pp. 234–241. https://doi.org/10.1007/978-3-319-24574-4_28
16. Milletari, F., Navab, N., & Ahmadi, S.-A. (2016). V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation. In *2016 Fourth International Conference on 3D Vision (3DV)*, pp. 565–571. https://doi.org/10.1109/3DV.2016.79
17. Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal Loss for Dense Object Detection. In *2017 IEEE International Conference on Computer Vision (ICCV)*, pp. 2999–3007. https://doi.org/10.1109/ICCV.2017.324
18. Qian, J., Wang, X., Dai, F., & Qiu, Z. (2026). Controlled Evaluation of Sentinel-2 Annual Compositing Strategies for Deep Learning-Based Mangrove Mapping in China. *Remote Sensing*, 18(17), 2975. https://doi.org/10.3390/rs18172975
19. Ministry of Earth Sciences / National Centre for Coastal Research (NCCR). (2025). *Lok Sabha Unstarred Question No. 541: Erosion-prone coastal districts in Andhra Pradesh (1990–2022 NCCR assessment)*. Parliament of India. https://sansad.in/getFile/lsapps/loksabhaquestions/annex/188/AU541_3jDeXt.pdf?source=lsapps
20. National Centre for Coastal Research (NCCR). (2018). *National Assessment of Shoreline Changes along Indian Coast (Status Report 1990–2016/2018)*. Ministry of Earth Sciences, Government of India. https://www.nccr.gov.in/sites/default/files/schangenew.pdf
21. Ministry of Environment, Forest and Climate Change (MoEFCC). (2021). *Gazette Notification S.O. 3922(E): Eco-Sensitive Zone of Coringa Wildlife Sanctuary (21 September 2021)*. The Gazette of India, Extraordinary, Part II, Section 3(ii). https://moef.gov.in/uploads/2020/08/coringa.pdf
22. Jayakumar, K. (2023). Spatio-temporal changes in the Godavari mangroves: A study examining land-use change and sustainable management. *Indian Journal of Geo-Marine Sciences*, 52(01), 15–23. https://doi.org/10.56042/ijms.v52i01.5436
23. Nageswara Rao, K., Subraelu, P., Naga Kumar, K. Ch. V., Demudu, G., Hema Malini, B., Rajawat, A. S., & Ajai. (2010). Impacts of sediment retention by dams on delta shoreline recession: evidences from the Krishna and Godavari deltas, India. *Earth Surface Processes and Landforms*, 35(7), 817–827. https://doi.org/10.1002/esp.1977
24. Global Mangrove Watch (GMW) & ESA WorldCover Datasets: Bunting, P., et al. (2026), *Global Mangrove Watch: Timeseries of Mangrove Extent* (`v4.1.12`, `1985–2025`), Zenodo, https://doi.org/10.5281/zenodo.21346457 (`CC BY 4.0`); *GMW v4.0 Reference Accuracy Samples*, Zenodo, https://doi.org/10.5281/zenodo.23806787 (`CC BY 4.0`); Zanaga, D., et al., *ESA WorldCover 10 m 2020 v100* (https://doi.org/10.5281/zenodo.5571936) and *2021 v200* (https://doi.org/10.5281/zenodo.7254221) (`CC BY 4.0`).
25. Bagaria, P., Mitra, D., Nandy, S., & Sivakumar, K. (2021). Shifting shoreline of the estuarine landscape in the East Godavari district of Andhra Pradesh, India. *Environmental Earth Sciences*, 80, 503. https://doi.org/10.1007/s12665-021-09790-5
26. Vaila, B., & Ilango, S. S. (2024). Shoreline changes over last five decades and predictions for 2032 and 2042: a case study of Kakinada coast, Southeast coast of India. *Spatial Information Research*, 32(3), 253–262. https://doi.org/10.1007/s41324-023-00557-7 *(Erratum: 32(3), 263, https://doi.org/10.1007/s41324-023-00562-w)*
27. Forest Survey of India (FSI) & Ministry of Environment, Forest and Climate Change. (2023 / 2025). *India State of Forest Report (ISFR) 2023, Vol. 1* (https://fsi.nic.in/uploads/isfr2023/isfr_book_eng-vol-1_2023.pdf) and *Lok Sabha Starred Question No. 322: Mangrove Forests in Andhra Pradesh* (24 March 2025, https://sansad.in/getFile/lsapps/loksabhaquestions/annex/184/AS322_gugkcU.pdf?source=lsapps).
28. Katiyar, M., Yadav, V., & Selvi, V. A. (2020). Estimation of total carbon stock of Kakinada mangrove using normalized difference vegetation index, East Godavari, Andhra Pradesh. *Indian Forester*, 146(7), 592–596. https://doi.org/10.36808/if/2020/v146i7/154252
29. Satyanarayana, B., Raman, A. V., Dehairs, F., Kalavati, C., & Chandramohan, P. (2002). Mangrove floristic and zonation patterns of Coringa, Kakinada Bay, East Coast of India. *Wetlands Ecology and Management*, 10, 25–37. https://doi.org/10.1023/A:1014345403103

---

## 10. Appendix

### Appendix A: Core Code Snippets

#### A.1 Spectral Indices & Pure-Python Otsu Threshold (`src/gee_composites.py`)

```python
def add_indices(img):
    ndvi = img.normalizedDifference(["B8", "B4"]).rename("NDVI")
    ndwi = img.normalizedDifference(["B3", "B8"]).rename("NDWI")
    mndwi = img.normalizedDifference(["B3", "B11"]).rename("MNDWI")
    return img.addBands([ndvi, ndwi, mndwi])


def otsu_threshold(counts, centers):
    """Otsu threshold from a histogram (pure python). Pixels > threshold are water-class."""
    ...
    sum_all = sum(c * x for c, x in zip(counts_f, centers_f))
    w0, sum0, best, best_xs = 0.0, 0.0, -1.0, []
    for c, x in zip(counts_f, centers_f):
        w0 += c
        w1 = total - w0
        if w0 == 0:
            continue
        if w1 == 0:
            break
        sum0 += c * x
        m0, m1 = sum0 / w0, (sum_all - sum0) / w1
        between = w0 * w1 * (m0 - m1) ** 2
        if between > best:
            best, best_xs = between, [x]
        elif between == best:
            best_xs.append(x)
    return sum(best_xs) / len(best_xs) if best_xs else nonzero[0]
```

#### A.2 Shoreline Contours, Normal Transects, and Rate Regression (`src/shoreline.py`)

```python
def make_transects(baseline, spacing=50.0, half_length=500.0, crs=None):
    """Perpendicular transects every `spacing` units along `baseline` (a LineString)."""
    _check_projected_crs(crs, label="Transect CRS")
    ...
    dists = np.arange(0.0, total + 1e-9, spacing)
    for i, d in enumerate(dists):
        p = baseline.interpolate(d)
        a = baseline.interpolate(max(d - 0.5, 0.0))
        b = baseline.interpolate(min(d + 0.5, total))
        tx, ty = b.x - a.x, b.y - a.y
        norm = np.hypot(tx, ty)
        nx, ny = ty / norm, -tx / norm  # right of baseline direction (sea side)
        line = LineString([(p.x - nx * half_length, p.y - ny * half_length),
                           (p.x + nx * half_length, p.y + ny * half_length)])
```

```python
def compute_rates(transects, intersections):
    """EPR and linear-regression rate (m/yr) per transect. Returns a GeoDataFrame."""
    ...
        if n >= 2:
            years = g.year.to_numpy(float)
            offs = g.offset.to_numpy(float)
            if years[-1] != years[0]:
                epr = (offs[-1] - offs[0]) / (years[-1] - years[0])
                lrr = np.polyfit(years, offs, 1)[0]
```

#### A.3 Pooled Otsu & Mangrove Mask Extraction (`src/mangrove.py`)

```python
def extract_mangrove_mask(ndvi, mndwi, coastal_strip, valid=None, water_mask=None,
                          ndvi_threshold=DEFAULT_NDVI_THRESHOLD, mndwi_threshold=None):
    """Identify mangrove pixels as vegetated non-water inside `coastal_strip`."""
    valid_mask = np.isfinite(ndvi) & np.isfinite(mndwi)
    if valid is not None:
        valid_mask &= np.asarray(valid, dtype=bool)
    if water_mask is None:
        water_mask, _ = compute_water_mask(mndwi, valid=valid_mask, threshold=mndwi_threshold)
    strip = np.asarray(coastal_strip, dtype=bool)
    return valid_mask & strip & (~np.asarray(water_mask, dtype=bool)) & (ndvi >= ndvi_threshold)
```

#### A.4 3-Class Label Construction & U-Net Training Loop (`src/unet.py`)

```python
def build_label_mask(water_mask, mangrove_mask, valid=None, ignore_index=IGNORE_INDEX):
    """Combine binary masks into 0=other, 1=water, 2=mangrove (and ignore_index where invalid)."""
    water = np.asarray(water_mask, dtype=bool)
    mangrove = np.asarray(mangrove_mask, dtype=bool)
    labels = np.zeros(water.shape, dtype=np.int64)
    labels[water] = 1
    labels[mangrove] = 2
    if valid is not None:
        labels[~np.asarray(valid, dtype=bool)] = ignore_index
    return labels


def fit_unet(yearly_patches, holdout_year, epochs=10, batch_size=8, lr=1e-3,
             loss_name="dice", classes=3, encoder_name="resnet34",
             encoder_weights="imagenet", device=None):
    device = device or default_device()
    train_items, val_items = split_by_year(yearly_patches, holdout_year)
    ...
    model = build_unet(
        in_channels=len(UNET_BANDS), classes=classes,
        encoder_name=encoder_name, encoder_weights=encoder_weights,
    ).to(device)
    loss_fn = build_loss(loss_name=loss_name, classes=classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for epoch in range(1, epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device=device)
        va_loss = evaluate_loss(model, val_loader, loss_fn, device=device)
```

---

### Appendix B: Sentinel-2 and Sentinel-1 Band Table

*(Band center wavelengths, FWHM, and spatial resolutions directly verified from `stac_sentinel2_l2a_44QPD_2018_2025_jan_apr.json` and `stac_sentinel1_rtc_orbit19_2018_2025_jan_apr.json`.)*

| Sensor / Product | Band | Common Name | Center Wavelength / Freq. | FWHM | Native Resolution | Cutout Grid Res. | Project Use |
|---|---|---|---|---:|---:|---:|---|
| Sentinel-2 L2A | `B2` | Blue | `0.490 µm` (`490 nm`) | `0.098 µm` | `10 m` | `10 m` | True-color RGB (`F3`), 7-band U-Net channel 1 |
| Sentinel-2 L2A | `B3` | Green | `0.560 µm` (`560 nm`) | `0.045 µm` | `10 m` | `10 m` | RGB, `NDWI`, `MNDWI`, U-Net channel 2 |
| Sentinel-2 L2A | `B4` | Red | `0.665 µm` (`665 nm`) | `0.038 µm` | `10 m` | `10 m` | RGB, `NDVI`, U-Net channel 3 |
| Sentinel-2 L2A | `B8` | NIR | `0.842 µm` (`842 nm`) | `0.145 µm` | `10 m` | `10 m` | `NDVI`, `NDWI`, U-Net channel 4 |
| Sentinel-2 L2A | `B11` | SWIR-1 | `1.610 µm` (`1610 nm`) | `0.143 µm` | `20 m` | `10 m` (nearest) | `MNDWI` water separation, U-Net channel 5 |
| Sentinel-2 L2A | `SCL` | Scene Class. | Categorical (`0–11`) | — | `20 m` | `10 m` (nearest) | Cloud, shadow, cirrus, and `SCL=2` audit mask |
| Sentinel-1 RTC | `VV` | Vertical-Vertical | `5.405 GHz` (C-band, `IW`) | — | `10 m` | `10 m` | Linear $\gamma^0 \to \text{dB}$ backscatter by class |
| Sentinel-1 RTC | `VH` | Vertical-Horizontal | `5.405 GHz` (C-band, `IW`) | — | `10 m` | `10 m` | Cross-pol volume scattering in mangrove canopies |

---

### Appendix C: Supplementary Maps and Per-Patch Health Summary

- **Annual Water Masks (`F4`):** Refer to Figure `F4` (`figures/f4_water_masks.png`) in Section `7.1`, generated at the pooled Otsu `MNDWI` threshold `0.081790`.
- **Per-Patch Mangrove Health Summary (`data/mangrove_patches.csv`):** Connected-component labeling on the `2018–2025` union mask (`min_patch_pixels = 100`, `1.0 ha`) tracked `127` patches across all `8` years (`1,016` rows; NDVI slope `min = -0.1992`, `median = +0.0015`, `mean = +0.0019`, `max = +0.0747 yr⁻¹`; `46` patches negative). Top 8 largest patches by `2018` area:

| Patch ID | `2018` Area (`ha`) | `2025` Area (`ha`) | Overall Mean `NDVI` | `NDVI` Slope (`yr⁻¹`) | Geographic Sector |
|---:|---:|---:|---:|---:|---|
| `1` | `11,939.82` | `12,763.67` | `0.7066` | `-0.0089` | Central Coringa Wildlife Sanctuary core |
| `64` | `4,455.89` | `4,326.98` | `0.8034` | `-0.0047` | Southern delta / Gautami inner mangrove |
| `91` | `3,200.40` | `2,876.01` | `0.7507` | `-0.0088` | Southern Gautami / Nilarevu reserve |
| `81` | `2,336.55` | `2,452.84` | `0.6913` | `-0.0025` | Gautami distributary islands |
| `94` | `1,997.16` | `2,085.96` | `0.6558` | `-0.0065` | Southern estuary creeks |
| `83` | `1,816.12` | `1,829.52` | `0.7395` | `-0.0019` | Central-south estuarine transition |
| `65` | `988.35` | `989.96` | `0.7952` | `-0.0050` | Mid-delta mangrove block |
| `102` | `358.22` | `315.44` | `0.7632` | `-0.0122` | Southern coastal fringe |

---

### Appendix D: Data Audit and Label Quality Log

#### D.1 Sentinel-2 L2A Scene Quality & `SCL` Audit (`2018–2025`, `5,774 × 2,704` px)

Directly compiled from `data/coringa_sources/imagery/manifest.json` and `report/tables/t1_study_area.csv`:

| Year | Scene Date | Processing Baseline | BOA Offset Sub. | Scene Cloud (%) | AOI Clear `SCL {4,5,6,7}` (%) | AOI Clear incl. `SCL=2` (%) |
|---:|---|---|---:|---:|---:|---:|
| `2018` | `2018-02-25` | `02.12` | `0` | `0.017%` | `94.38%` | `99.893%` |
| `2019` | `2019-03-17` | `02.12` | `0` | `0.038%` | `94.50%` | `99.425%` |
| `2020` | `2020-03-26` | `02.12` | `0` | `0.049%` | `94.31%` | `99.769%` |
| `2021` | `2021-03-06` | `02.12` | `0` | `0.021%` | `92.94%` | `99.874%` |
| `2022` | `2022-01-30` | `04.00` | `1000` | `0.015%` | `99.92%` | `99.987%` |
| `2023` | `2023-03-01` | `05.10` | `1000` | `0.006%` | `99.86%` | `99.981%` |
| `2024` | `2024-03-30` | `05.10` | `1000` | `0.138%` | `99.66%` | `99.737%` |
| `2025` | `2025-02-13` | `05.11` | `1000` | `0.571%` | `99.80%` | `99.954%` |

- **Key finding:** All 8 annual cutouts exhibit `< 0.6%` scene-wide cloud cover (`< 0.25%` inside AOI). Under `PB 02.12` (`2018–2021`), Sen2Cor assigns `4.9–6.9%` of valid AOI pixels (`769,340–1,081,888` px/scene; `3,563,848` pooled pixel-years) to `SCL = 2` (*Dark Area Pixels*), which `WorldCover 2020/2021` overlays show are dominated by cropland (`43.17–53.78%` pooled), water (`12.91–27.86%`), trees (`10.34–10.85%`), wetland/bare land, and mangrove (`5.17–5.20%`); retaining `SCL in {2, 4, 5, 6, 7}` preserves these valid coastal pixels.

#### D.2 Label Cross-Audit (`GMW v4.1.12` vs. `ESA WorldCover`, `GMW v4.0` Points & `Esri Wayback` Visual Audit)

Directly verified from `data/coringa_sources/labels/manifest.json`, `report/tables/baseline_validation.json`, `report/tables/unet_spatial_holdout.json`, and `report/tables/gmw_visual_audit.csv`:

- **AOI Coverage Check (`2020` / `2025`):** Reprojected onto the `5,774 × 2,704` `EPSG:32644` grid via `Resampling.nearest`, `GMW v4.1.12` covers `19,269.09 ha` (`2020`) and `19,905.82 ha` (`2025`), compared against `ESA WorldCover` Class `95` estimates of `20,869.86 ha` (`2020 v100`) and `20,967.83 ha` (`2021 v200`).
- **Independent Reference Points (`gmw_v40_acc_pts_godavari.geojson`):** Of `1,000` total Godavari accuracy points, `958` fall inside the `5,774 × 2,704` S2 grid (`454` Mangrove, `504` Other) and `42` lie outside. Across `2018–2025`, the index baseline achieves `OA = 0.8633–0.8786`, `Mangrove F1 = 0.8536–0.8684`, and `Mangrove IoU = 0.7446–0.7673` against these point labels.
- **Baseline vs. U-Net Validation, Persistence & Spatial Holdout (`2025` & `GMW v4.0` Points):** On `958` in-grid `GMW v4.0` human-interpreted points, U-Net improved `OA` from `0.8674` (`127` errors) to **`0.9749`** (`24` errors; `Mangrove IoU = 0.9483`, `F1 = 0.9735`). On the full `15,605,772`-pixel held-out `2025` scene against `GMW v4.1.12` + `water_2025.tif`, U-Net achieved **`mean IoU = 0.9603`**, **`macro F1 = 0.9797`**, and **`OA = 0.9821`** (`Mangrove IoU = 0.9483` vs. Baseline `0.5677`), while `GMW 2024` persistence scores **`IoU = 0.9940`** on the identical valid mask. On the spatially disjoint `2025` block (`rows 3608–5052`, `256 px` buffer, `3,902,596` valid px, `5,525.56 ha` GMW), spatial-holdout U-Net scored `IoU = 0.9072` vs. same-block temporal U-Net `0.9321` and block persistence `0.9929`.
- **Baseline vs. `WorldCover` 3-Class Agreement:** On the `10 m` `WorldCover` grid (`other`, `water`, `mangrove`), the pooled baseline scores `OA = 0.8132`, `mean IoU = 0.6698`, `macro F1 = 0.8001` in `2020` (affected by late-March sun glint) and **`OA = 0.8664`, `mean IoU = 0.7261`, `macro F1 = 0.8348`** in `2021`.
- **Visual Audit of `GMW v4.1.12` (`2025`) vs. High-Res `Esri Wayback` WMTS (`rel=52304`, `2025-09-04`):** Performed via `agent/VLM visual inspection of Esri Wayback WMTS + S2 RGB` (`scripts/audit_gmw_sample.py`, `report/tables/gmw_visual_audit.csv`, **Figure F12**) across four `256 × 256` (`2.56 × 2.56 km`) windows:

| Window | Regime (`bounds_utm44n`) | GMW / Water (`ha`) | GMW–Water Overlap | Inside 6 km Strip | Observed Commission / Omission (`agent/VLM visual inspection of Esri Wayback WMTS + S2 RGB`) |
|---|---|---:|---:|---:|---|
| `W1_coastal_fringe` | Coastal fringe (Coringa Bay / Seaward) | `362.17` / `290.82` | `10.05 ha` (`2.77%`) | `100.0%` | Labels `10–25 m` interior tidal creeks and steps `~25 m` onto seaward surf/sand; minimal canopy omission along scalloped SE beach gaps. |
| `W2_interior_creek` | Interior tidal creek (Coringa WLS) | `649.99` / `9.79` | `6.81 ha` (`1.05%`) | `100.0%` | Resolves main NW creek head but bridges narrower `20–40 m` E–SE creek arm as mangrove; virtually zero closed-canopy omission. |
| `W3_inland_strip_aquaculture` | Inland 6 km strip / aquaculture edge | `590.33` / `4.57` | `0.28 ha` (`0.05%`) | `21.67%` | Minor SW bund/scrub commission (main ponds excluded); confirms `78.33%` of western GMW mangroves lie outside the dashed `6 km` strip. |
| `W4_pond_water_overlap` | Gautami pond / creek water overlap | `575.39` / `79.62` | `32.68 ha` (`5.68%`) | `100.0%` | Water over a `~150–200 m` E-central patch west of a small S2 cloud spot (cause unconfirmed: cloud/shadow or real clearing) plus unmasked `20–30 m` NW tributaries; minimal SE overhang omission. |

![Visual GMW v4.1.12 sample audit against Esri Wayback WMTS and Sentinel-2 RGB](figures/f12_gmw_visual_audit.png)  
*Figure F12: Visual audit of `GMW v4.1.12` (`2025`) mangrove polygons across four `2.56 × 2.56 km` diagnostic windows (`W1–W4`), pairing high-resolution `Esri Wayback` WMTS (`rel=52304`, `2025-09-04`), `2025-02-13` Sentinel-2 `10 m` RGB, and GMW vs. Otsu water overlap (`report/tables/gmw_visual_audit.csv`, evaluated by `agent/VLM visual inspection of Esri Wayback WMTS + S2 RGB`).*
