# Handoff: IOMP 203 Coastal Erosion & Mangrove Tracker

Written 2026-12-19; updated 2026-12-20. Read `IOMP 203 Working Doc.md` first (plan, formulas, risks, viva Qs).

## Locked decisions (defaults, accepted by "continue", not by faculty)
Coringa/Godavari delta AP; 2018-2025; Sentinel-2 + Sentinel-1 (no Landsat); Global Mangrove Watch labels (licence/version NOT confirmed); Streamlit + Folium; 3-5 hand-digitised shorelines.

## Done (tested)
| File | State | Tested |
|---|---|---|
| `README.md`, `requirements.txt`, `.gitignore`, folders | scaffold; local git repo (`git init` + first commit) | `.gitignore` verified (`git check-ignore`: `.venv/`, `data/*`, exports, weights) |
| `src/shoreline.py` | extract shoreline, transects, EPR + regression rate | self-test passes in `.venv`: 2.0 m/yr recovered on 8 transects |
| `src/gee_composites.py` | Jan-Apr SCL-masked S2 median composites, NDVI/NDWI/MNDWI, Otsu, tiled Drive export, CLI | `--self-check` OK in `.venv` (pure-python only) |
| `dashboard/app.py` | Streamlit skeleton, MOCK data | headless `AppTest` passes in `.venv` (no exceptions); not viewed in a browser |
| `report/outline.md` | expanded outline, 16 figures/tables, 10 starter refs | refs unverified |

Local venv: `.venv/` (Python 3.13.5); all `requirements.txt` packages installed (`pip check` clean, all 12 imports OK). System Python 3.15 has no scikit-image wheel; use `.venv` (Python 3.13).

## Known gaps / check first
- GEE code never run (no auth). AOI bounds (82.2-82.4 E, 16.7-16.9 N) approximate: verify against the delta. `water_mask_otsu` assumes histogram keys `histogram`/`bucketMeans`.
- `shoreline.py`: baseline must be in a projected CRS (metres); real rasters untested.
- Dashboard uses mock data only; run `.venv/bin/streamlit run dashboard/app.py` once to inspect in a browser.
- Local git repo created (no remote yet). Sentinel-1 not used anywhere yet.
- Working-doc checkboxes beyond the six decisions and Python libraries are open; work log updated 2026-12-20.

## Blockers (user only)
1. Earth Engine account approved + Cloud project linked, then `earthengine authenticate`.
2. Faculty answers: Landsat OK? one site OK? TRL-3 demo vs deployed dashboard? template + deadline? title fixed?
3. Confirm GMW licence and version.

## Next steps (in order)
1. Unblock GEE; run `python src/gee_composites.py --years 2018-2025 --export`; eyeball RGB per year (Week 1).
2. Fix AOI/histogram assumptions found on the first run; water masks per year (Week 2).
3. Feed masks into `shoreline.py`; reproject baseline to UTM 44N; map hotspots (Week 3).
4. Mangrove area + NDVI health, then the no-ML baseline demo = first hard milestone (Week 4).
5. Replace dashboard mock data with real outputs (Week 7). U-Net (Weeks 5-6) is optional; if late, ship the index baseline as the main result.
6. Add real dates to the work plan once the college schedule is known; log each session in the working doc.

## Swarm lanes for later
Independent file lanes work well: composites/indices, shoreline module, dashboard, report. U-Net training (`src/unet.py`, `notebooks/`) and validation metrics (IoU/F1/shoreline error) are not started.
