# Tide data needed for tidal normalisation

Why: each annual Sentinel-2 shoreline is captured at a different tide. A vertical water-level difference `dh` moves the horizontal waterline by `dh / tan(beta)`. On a 1 degree beach (`tan beta` about 0.0175) a 1.34 m spring range is about 77 m. Shorelines are not comparable until each is corrected to one reference level.

Status: `src/tide.py` has the correction function and its unit test (`tests/test_tide.py`). **The pipeline does not apply it yet**, and no tide values exist in the repo. Nothing here invents tide data.

## 1. What you need to provide

1. **Tide height at each acquisition time.** Eight times are in `report/tables/t_acquisition_times.csv` (UTC and IST). Fill the empty `tide_m` column for each year. Times are about 04:57 UTC (10:27 IST), so the tide is a mid-morning value, not the daily mean.
2. **A reference level** `h_ref`, in the same datum as `tide_m`. Choose mean sea level (MSL) or another level, and state which one.
3. **Beach slope `tan beta` per segment**, from a measured profile, a DEM, or a survey. If none exists yet, run a sensitivity over 0.005 to 0.02 and report the range. Do not use a single guessed value as a result.

## 2. Options for the tide heights

| Option | What it gives | Notes |
|---|---|---|
| **Gauge data: INCOIS Kakinada** (`data/coringa_sources/shorelines_and_tides/incois_kakinada_30d.json` is only the last 30 days, 2026) | Measured height at the site | Best local source. Request 2018-2025 delayed-mode hourly data from INCOIS (OMDA, incois.gov.in). Kakinada is not in UHSLC, PSMSL or IOC catalogues. |
| **Survey of India tide tables / harmonic constants** (surveyofindia.gov.in, tidal data) | Predicted heights for Kakinada or nearby ports, with chart datum | Official. Check which datum the tables use and convert to MSL with the published chart-datum offset. |
| **TPXO (OSU Tidal Prediction, free registration)** | Global model prediction at any lat/lon | Model output, not measurement. Record the model and version. Predictions are not validated for this delta. |
| **FES2014 / FES2022 (AVISO+, free registration)** | Global model prediction | Same caveat as TPXO. Use via a tidal library (for example pyTMD or pyfes); check the library docs before use. |
| **Visakhapatnam (UHSLC 157, PSMSL 414)** | Measured, but about 150 km away | Fallback only. Tidal phase and range differ along the coast; state this in the report. |

Preferred: INCOIS delayed-mode data for the 8 times, with a Survey of India datum check. Use TPXO or FES only if the gauge request is refused, and say so.

## 3. How to feed the values in

1. Fill `tide_m` in `report/tables/t_acquisition_times.csv` (metres, same datum as `h_ref`). Leave it empty if unknown. Do not put in a guess.
2. Use the correction in code:

```python
from src import tide
corrected = tide.correct_offset(raw_offset_m, tide_m, ref_tide_m, tan_beta)
```

- `raw_offset_m`: offset from `src.shoreline.transect_intersections` (seaward positive).
- `tide_m`: height at that year's acquisition (NaN passes through as NaN).
- `ref_tide_m`: your reference level.
- `tan_beta`: beach slope, must be finite and greater than 0.

3. Apply it per year and per segment, then recompute the rates from the corrected offsets. No script does this yet; it needs adding after the tide heights exist.

## 4. Checks before using the numbers

- Time zone: acquisition times are UTC in the STAC data. Convert carefully when matching tide tables, which are often IST.
- Datum: confirm `tide_m` and `ref_tide_m` share a datum (MSL or chart datum). Mixing them shifts every shoreline by a constant.
- Sign: a higher tide moves the observed waterline landward, so the correction moves it seaward. A sign error would double the error, so check one year by hand.
- Report the slope sensitivity. The correction scales with `1 / tan beta`.
