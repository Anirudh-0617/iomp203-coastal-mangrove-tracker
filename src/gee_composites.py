"""Sentinel-2 dry-season (Jan-Apr) yearly median composites for the Coringa/Godavari delta AOI.

Usage:
  python gee_composites.py --self-check
  python gee_composites.py --years 2018 2025 --export --tile-deg 0.05 --folder CEMT_composites
  python gee_composites.py --years 2021 --water-threshold

Requires earthengine-api and `ee.Authenticate()` / `ee.Initialize(project=...)` for anything except --self-check.
"""
import argparse

try:
    import ee
except ImportError:  # --self-check must work without earthengine-api installed
    ee = None

AOI_BOUNDS = (82.2, 16.7, 82.4, 16.9)  # lon_min, lat_min, lon_max, lat_max (approx. Coringa/Godavari delta)
S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"  # harmonized: post-2022 offset already removed, so /10000 for all years
DRY_MONTHS = (1, 4)  # Jan-Apr inclusive
MAX_CLOUD_PCT = 60
SCL_KEEP = (4, 5, 6, 7)  # vegetation, bare soil, water, unclassified; drops cloud/shadow/cirrus/snow
RAW_BANDS = ["B3", "B4", "B8", "B11"]
INDEX_BANDS = ["NDVI", "NDWI", "MNDWI"]
EXPORT_BANDS = RAW_BANDS + INDEX_BANDS
SCALE_M = 10
CRS = "EPSG:32644"  # UTM 44N, covers lon 78-84


def aoi_geometry():
    lo, la, lo2, la2 = AOI_BOUNDS
    return ee.Geometry.Rectangle([lo, la, lo2, la2])


def mask_scl(img):
    scl = img.select("SCL")
    ok = scl.eq(SCL_KEEP[0])
    for code in SCL_KEEP[1:]:
        ok = ok.Or(scl.eq(code))
    return img.updateMask(ok)


def scale_reflectance(img):
    return img.select(RAW_BANDS).divide(10000).copyProperties(img, ["system:time_start"])


def add_indices(img):
    ndvi = img.normalizedDifference(["B8", "B4"]).rename("NDVI")
    ndwi = img.normalizedDifference(["B3", "B8"]).rename("NDWI")
    mndwi = img.normalizedDifference(["B3", "B11"]).rename("MNDWI")
    return img.addBands([ndvi, ndwi, mndwi])


def dry_season_composite(year, region=None):
    """Cloud-masked (SCL) Jan-Apr median with NDVI/NDWI/MNDWI, clipped to region."""
    region = region or aoi_geometry()
    start = f"{year}-{DRY_MONTHS[0]:02d}-01"
    end = f"{year}-{DRY_MONTHS[1] + 1:02d}-01"
    col = (
        ee.ImageCollection(S2_COLLECTION)
        .filterBounds(region)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MAX_CLOUD_PCT))
        .map(mask_scl)
        .map(scale_reflectance)
        .map(add_indices)
    )
    return col.median().clip(region).set({"year": year, "aoi": str(AOI_BOUNDS)})


def otsu_threshold(counts, centers):
    """Otsu threshold from a histogram (pure python). Pixels > threshold are water-class."""
    total = sum(counts)
    if total == 0:
        raise ValueError("empty histogram")
    sum_all = sum(c * x for c, x in zip(counts, centers))
    w0 = 0.0
    sum0 = 0.0
    best, thr = -1.0, centers[0]
    for c, x in zip(counts, centers):
        w0 += c
        w1 = total - w0
        if w0 == 0:
            continue
        if w1 == 0:
            break
        sum0 += c * x
        m0 = sum0 / w0
        m1 = (sum_all - sum0) / w1
        between = w0 * w1 * (m0 - m1) ** 2
        if between > best:
            best, thr = between, x
    return thr


def water_mask_otsu(index_img, band="MNDWI", region=None, buckets=256):
    """Otsu-threshold an index band over region. Returns (water_mask_image, threshold_float)."""
    region = region or aoi_geometry()
    hist = (
        index_img.select(band)
        .reduceRegion(
            reducer=ee.Reducer.histogram(buckets),
            geometry=region,
            scale=SCALE_M,
            maxPixels=1e9,
        )
        .get(band)
        .getInfo()
    )
    thr = otsu_threshold(hist["histogram"], hist["bucketMeans"])
    return index_img.select(band).gt(thr).rename("water"), thr


def tiles(deg):
    """Split AOI bounds into a grid of rectangles no larger than deg x deg."""
    lo, la, lo2, la2 = AOI_BOUNDS
    out = []
    x = lo
    while x < lo2 - 1e-9:
        y = la
        while y < la2 - 1e-9:
            out.append((x, y, min(x + deg, lo2), min(y + deg, la2)))
            y += deg
        x += deg
    return out


def export_year_tiles(year, tile_deg=0.05, folder="CEMT_composites"):
    comp = dry_season_composite(year).select(EXPORT_BANDS).toFloat()
    tasks = []
    for i, (x0, y0, x1, y1) in enumerate(tiles(tile_deg)):
        geom = ee.Geometry.Rectangle([x0, y0, x1, y1])
        task = ee.batch.Export.image.toDrive(
            image=comp.clip(geom),
            description=f"s2_dry_{year}_tile{i:02d}",
            folder=folder,
            fileNamePrefix=f"s2_dry_{year}_tile{i:02d}",
            region=geom,
            scale=SCALE_M,
            crs=CRS,
            maxPixels=1e9,
        )
        task.start()
        tasks.append(task)
    return tasks


def _self_check():
    def nd(a, b):
        return 0.0 if (a + b) == 0 else (a - b) / (a + b)

    assert abs(nd(0.5, 0.1) - 0.4 / 0.6) < 1e-12  # NDVI-style formula
    assert nd(0.0, 0.0) == 0.0  # zero-denominator guard
    assert abs(nd(0.3, 0.1) - 0.5) < 1e-12  # MNDWI water-like: green > SWIR
    # bimodal histogram: low mode (x=0,1) and high mode (x=4,5); threshold must separate them
    thr = otsu_threshold([10, 10, 0, 0, 10, 10], [0, 1, 2, 3, 4, 5])
    assert 1 <= thr < 4, thr
    assert len(tiles(0.05)) == 16  # 0.2 x 0.2 deg AOI in 0.05 deg tiles
    print("self-check OK")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-check", action="store_true", help="run pure-python checks (no GEE auth)")
    p.add_argument("--years", type=int, nargs="+", default=list(range(2018, 2026)),
                   help="single year, or 'start end' range when two values given")
    p.add_argument("--export", action="store_true", help="start Drive export tasks")
    p.add_argument("--tile-deg", type=float, default=0.05)
    p.add_argument("--folder", default="CEMT_composites")
    p.add_argument("--water-threshold", action="store_true", help="print Otsu MNDWI threshold per year")
    p.add_argument("--project", default=None, help="GEE cloud project id for ee.Initialize")
    args = p.parse_args()

    if args.self_check:
        _self_check()
        return

    if ee is None:
        raise SystemExit("earthengine-api not installed: pip install earthengine-api")
    ee.Initialize(project=args.project)

    years = list(range(args.years[0], args.years[1] + 1)) if len(args.years) == 2 else args.years
    for y in years:
        if args.water_threshold:
            comp = dry_season_composite(y)
            _, thr = water_mask_otsu(comp, "MNDWI")
            print(f"{y} MNDWI Otsu threshold: {thr:.4f}")
        if args.export:
            tasks = export_year_tiles(y, args.tile_deg, args.folder)
            print(f"{y}: started {len(tasks)} export tasks -> Drive/{args.folder}")


if __name__ == "__main__":
    main()
