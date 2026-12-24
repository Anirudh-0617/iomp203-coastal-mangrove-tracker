# Hand-digitising reference shorelines (QGIS)

Goal: trace 8 reference shorelines from Sentinel-2 chips so `scripts/eval_reference_shorelines.py` can score the 2018-2025 predicted shorelines.

## Files in this kit

| File | What it is |
|---|---|
| `data/digitising_kit/reference_template.gpkg` | GeoPackage, CRS EPSG:32644. Layer `sites` = 8 chip extents (2.4 km squares). Layer `reference` = empty line layer with fields `year` (int), `segment` (text), `digitiser` (text), `date` (text). |
| `data/digitising_kit/chips/*.tif` | 8 georeferenced 3-band uint8 RGB chips (240 x 240 px, 10 m), EPSG:32644, from the local Sentinel-2 L2A cutouts. Chip name = site, segment, year, scene date. |
| `data/digitising_kit/sites.csv` | Site table: `site_id`, `segment`, `year`, `transect_id`, `s2_date`, `chip_file`. |

Sites (2 per segment, at 30% and 70% along the baseline):

| site_id | segment | year | scene date |
|---|---|---|---|
| S01 | gautami_outer | 2018 | 2018-02-25 |
| S02 | gautami_outer | 2025 | 2025-02-13 |
| S03 | coringa_kakinada_bay | 2019 | 2019-03-17 |
| S04 | coringa_kakinada_bay | 2023 | 2023-03-01 |
| S05 | hope_island_outer | 2020 | 2020-03-26 |
| S06 | hope_island_outer | 2024 | 2024-03-30 |
| S07 | hope_island_bay | 2021 | 2021-03-06 |
| S08 | hope_island_bay | 2022 | 2022-01-30 |

Note: the task named `scripts/evaluate_against_reference.py`. That file does not exist. The scorer is `scripts/eval_reference_shorelines.py`, and its default reference path is `data/reference_shorelines_utm44n.geojson`. Use `--ref` as below.

## Steps in QGIS

1. Project > Properties > CRS: set **EPSG:32644 (WGS 84 / UTM zone 44N)**.
2. Drag `data/digitising_kit/reference_template.gpkg` into QGIS. Tick both layers (`sites`, `reference`).
3. Drag the chips in `data/digitising_kit/chips/` into QGIS (Layer > Add Layer > Raster). Each chip is georeferenced, so it lines up with its site polygon. Use one chip at a time: hide the others.
4. Select the `reference` layer. Toggle editing (pencil icon). Use Add Line Feature (`Ctrl+.`).
5. Trace one line per site, over the chip extent of that site, for the chip's year. Click along the waterline and right-click to finish.
6. Fill the attributes:
   - `year`: the integer year from `sites.csv` (e.g. `2018`).
   - `segment`: the segment name from `sites.csv`.
   - `digitiser`: your initials.
   - `date`: the imagery capture date, `YYYY-MM-DD` (from `s2_date` in `sites.csv`, or the Wayback `SRC_DATE` if you use a Wayback chip).
7. Save edits, then toggle editing off.

### What to trace

- The **instantaneous land-water edge** at the image date: where open water meets land, mangrove fringe, or bare sand.
- Do not trace a mudflat as water unless it is clearly submerged.
- Keep one continuous line across the chip, from one edge to the other. Do not cross islands or creek mouths unless the shore does.
- If the shore is unclear (cloud shadow, turbid water, mangrove canopy), skip that site and record why in a note.
- The scorer clips predictions to a 1 km corridor around your lines, so trace the full visible shore inside the chip.

## Save for the scorer

1. Right-click the `reference` layer > Export > Save Features As.
2. Format: **GeoJSON**. CRS: **EPSG:32644**. File name: `data/reference_digitised.geojson`.
3. Check the file opens with the `year` field as an integer and the geometry as LineString.
4. Run:

```
.venv/bin/python scripts/eval_reference_shorelines.py --eval --ref data/reference_digitised.geojson
```

The script writes `report/tables/reference_shoreline_corridor.csv` and `report/tables/reference_shoreline_transects.csv`. Do not commit those until they are checked.

## Caveats

- **Same-scene tracing checks the method, not ground truth.** Tracing the same Sentinel-2 scene the model used tests whether the extraction and digitising agree. It does not give an independent check. Where dates line up, use the Esri Wayback chips in `data/wayback_chips/` as an independent reference. For example, `wayback_rel32553_20240330_hope_spit.tif` is dated 2024-03-30, the same day as S06.
- Record the true capture date in `date`. Do not copy the release date.
- The predicted shorelines are not yet tide-corrected (see `docs/tide_data_guide.md`). A single image shifts the shoreline by up to about 77 m at a 1.34 m spring tide on a 1 degree slope. Score with this in mind.
- Eight lines give a small sample. Report the result as indicative.
