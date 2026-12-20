# Coastal Erosion & Mangroves Health Satellite Tracker

IOMP 203 (SDG 14, target 14.2). Measures shoreline change (m/yr) and mangrove area and health for the Coringa / Godavari delta (Andhra Pradesh), 2018 to 2025, using Sentinel-2 and Sentinel-1 in Google Earth Engine, and shows the results on a Streamlit + Folium dashboard.

## Goal

- Shoreline change rates from yearly water masks, checked against 3 to 5 hand-digitised shorelines.
- Mangrove area, net change and NDVI health per patch, with a no-ML baseline and a U-Net comparison.
- Interactive dashboard: year slider, before/after swipe, erosion map, mangrove chart, exports.

Working notes: `IOMP 203 Working Doc.md`.

## Setup

1. Google Earth Engine account approved (non-commercial), linked to a Google Cloud project.
2. Create and activate a Python 3.10+ environment:
   ```
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Authenticate Earth Engine once:
   ```
   earthengine authenticate
   ```
4. Colab (optional, for U-Net training): use a GPU runtime.

## Run

1. Notebooks in `notebooks/` run in order: composites, indices and water masks, shorelines and transects, mangroves, U-Net, validation.
2. Exports from Earth Engine land in Google Drive (GeoTIFF, GeoJSON). Copy them into `data/`.
3. Scripts shared by notebooks live in `src/`.
4. Start the dashboard:
   ```
   streamlit run dashboard/app.py
   ```
5. Report figures and tables go to `report/`.

## Folder map

| Folder | Contents |
|---|---|
| `data/` | Local exports: AOI, yearly composites, masks, shorelines, labels. Large files are git-ignored. |
| `notebooks/` | Step-by-step Earth Engine and Python notebooks. |
| `src/` | Reusable Python code (indices, shoreline, transects, U-Net). |
| `dashboard/` | Streamlit + Folium app. |
| `report/` | Figures, result tables, report and slides. |

`requirements.txt` lists the Python libraries. `.gitignore` keeps data exports, model weights and environments out of git.
