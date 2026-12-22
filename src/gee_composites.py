"""Sentinel-2 and Sentinel-1 dry-season (Jan-Apr) yearly median composites for the Coringa/Godavari delta AOI.

Usage:
  python gee_composites.py --self-check
  python gee_composites.py --years 2018 2025 --export --tile-deg 0.05 --folder CEMT_composites
  python gee_composites.py --years 2018 2025 --aoi expanded --include-scl2 --export --project <PROJECT_ID>
  python gee_composites.py --years 2018 2025 --export --sensor s1
  python gee_composites.py --years 2021 --water-threshold --rgb-preview

Requires earthengine-api, `earthengine authenticate`, and either `earthengine set_project <PROJECT_ID>`
or `--project <PROJECT_ID>` / `initialize_ee(project=...)` for anything except --self-check.
"""
import argparse
import json
import math
import os
from pathlib import Path
import urllib.parse
import urllib.request

try:
    import ee
except ImportError:  # --self-check must work without earthengine-api installed
    ee = None

AOI_BOUNDS = (82.2, 16.7, 82.4, 16.9)  # lon_min, lat_min, lon_max, lat_max (legacy compact Coringa AOI)
CORINGA_EXPANDED_AOI_BOUNDS = (82.15, 16.50, 82.40, 17.02)  # full Coringa WLS, Hope Island, Kakinada Bay & Gautami/Nilarevu mouths
AOI_PRESETS = {
    "default": AOI_BOUNDS,
    "current": AOI_BOUNDS,
    "current_aoi_bounds": AOI_BOUNDS,
    "expanded": CORINGA_EXPANDED_AOI_BOUNDS,
    "coringa_expanded": CORINGA_EXPANDED_AOI_BOUNDS,
    "coringa_expanded_aoi": CORINGA_EXPANDED_AOI_BOUNDS,
}
S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"  # harmonized: post-2022 offset already removed, so /10000 for all years
S1_COLLECTION = "COPERNICUS/S1_GRD"  # terrain-corrected GRD backscatter in dB (MPC sentinel-1-rtc uses linear gamma0)
DRY_MONTHS = (1, 4)  # Jan-Apr inclusive
MAX_CLOUD_PCT = 60
SCL_KEEP = (4, 5, 6, 7)  # vegetation, bare soil, water, unclassified; drops cloud/shadow/cirrus/snow
SCL_DARK_AREA = 2  # PB 02.12 (2018-2021) labels ~5-7% of turbid/dark coastal water as SCL=2
SCL_KEEP_WITH_DARK = (SCL_DARK_AREA, *SCL_KEEP)  # (2, 4, 5, 6, 7) parity with data/coringa_sources/ workflow
RAW_BANDS = ["B2", "B3", "B4", "B8", "B11"]
INDEX_BANDS = ["NDVI", "NDWI", "MNDWI"]
EXPORT_BANDS = RAW_BANDS + INDEX_BANDS
S1_MODE = "IW"
S1_BANDS = ["VV", "VH"]
S1_MIN_VV_DB = -30.0  # drops swath-edge border noise artifacts (< -30 dB)
S1_ANGLE_BOUNDS = (29, 46)  # standard IW swath incidence angle range (deg)
S1_ORBITS = ("ASCENDING", "DESCENDING")
EXPORT_NODATA = -9999.0
SCALE_M = 10
CRS = "EPSG:32644"  # UTM 44N, covers lon 78-84


def resolve_aoi_bounds(bounds=None):
    """Resolve None, preset name ('default'/'expanded'), or (lon_min, lat_min, lon_max, lat_max)."""
    if bounds is None:
        return AOI_BOUNDS
    if isinstance(bounds, str):
        key = bounds.strip().lower()
        if key not in AOI_PRESETS:
            raise ValueError(f"Unknown AOI preset {bounds!r}; expected one of {tuple(AOI_PRESETS)}")
        return AOI_PRESETS[key]
    try:
        vals = tuple(bounds)
    except TypeError as exc:
        raise ValueError(f"AOI bounds must be a preset name or 4-tuple, got {bounds!r}") from exc
    if len(vals) != 4 or any(isinstance(v, bool) for v in vals):
        raise ValueError(f"AOI bounds must have 4 numeric values (lon_min, lat_min, lon_max, lat_max), got {bounds!r}")
    try:
        lo, la, lo2, la2 = (float(v) for v in vals)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"AOI bounds must be numeric, got {bounds!r}") from exc
    if not all(math.isfinite(v) for v in (lo, la, lo2, la2)):
        raise ValueError(f"AOI bounds must be finite, got {bounds!r}")
    if not (-180.0 <= lo < lo2 <= 180.0 and -90.0 <= la < la2 <= 90.0):
        raise ValueError(f"AOI bounds must satisfy -180<=lon_min<lon_max<=180 and -90<=lat_min<lat_max<=90, got {bounds!r}")
    return (lo, la, lo2, la2)


def resolve_scl_keep(scl_keep=None, include_scl2=False):
    """Return SCL class codes to retain, optionally including SCL=2 for PB 02.12 dark coastal water."""
    if scl_keep is None:
        codes = list(SCL_KEEP)
    else:
        if isinstance(scl_keep, (str, bytes)):
            raise ValueError(f"scl_keep must be a sequence of integer SCL codes, got {scl_keep!r}")
        codes = []
        for raw in scl_keep:
            if isinstance(raw, bool) or not isinstance(raw, int):
                raise ValueError(f"SCL codes must be integers in 0..11, got {raw!r}")
            if not (0 <= raw <= 11):
                raise ValueError(f"SCL codes must be in 0..11, got {raw!r}")
            if raw not in codes:
                codes.append(raw)
        if not codes:
            raise ValueError("scl_keep must not be empty")
    if include_scl2 and SCL_DARK_AREA not in codes:
        codes = [SCL_DARK_AREA, *codes]
    return tuple(codes)


def _configured_ee_project():
    """Return Google Cloud project ID saved via `earthengine set_project <PROJECT_ID>`, if any."""
    try:
        cred_path = (
            Path(ee.oauth.get_credentials_path())
            if ee is not None and hasattr(ee, "oauth") and hasattr(ee.oauth, "get_credentials_path")
            else Path.home() / ".config" / "earthengine" / "credentials"
        )
        if not cred_path.exists():
            return None
        data = json.loads(cred_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    proj = data.get("project") if isinstance(data, dict) else None
    if isinstance(proj, str):
        proj = proj.strip()
        return proj or None
    return str(proj) if proj is not None else None


def initialize_ee(project=None):
    """Initialize Earth Engine with explicit `project` or saved `earthengine set_project` config."""
    if ee is None:
        raise RuntimeError("earthengine-api not installed: pip install earthengine-api")

    if project is not None:
        if isinstance(project, bool):
            raise ValueError(f"project must be a Google Cloud project ID string, got {project!r}")
        resolved_project = str(project).strip()
        if not resolved_project:
            raise ValueError("project must be a non-empty Google Cloud project ID")
    else:
        resolved_project = os.environ.get("EE_PROJECT", "").strip() or None

    try:
        ee.Initialize(project=resolved_project)
    except Exception as exc:
        saved_project = _configured_ee_project()
        active_project = resolved_project or saved_project
        if not active_project:
            raise RuntimeError(
                "Earth Engine initialization failed (no Google Cloud project configured). "
                "Run `.venv/bin/earthengine authenticate` (once), then either "
                "`.venv/bin/earthengine set_project <PROJECT_ID>` or pass `--project <PROJECT_ID>` "
                f"(or `initialize_ee(project=...)`). Original error: {exc}"
            ) from exc
        raise RuntimeError(
            f"Earth Engine initialization failed for project {active_project!r}. "
            "Check `.venv/bin/earthengine authenticate`, Earth Engine access registration, and "
            f"that the Earth Engine API is enabled for {active_project!r}. Original error: {exc}"
        ) from exc
    return resolved_project or _configured_ee_project()


def aoi_geometry(bounds=None):
    lo, la, lo2, la2 = resolve_aoi_bounds(bounds)
    return ee.Geometry.Rectangle([lo, la, lo2, la2])


def mask_scl(img, scl_keep=None, include_scl2=False):
    codes = resolve_scl_keep(scl_keep=scl_keep, include_scl2=include_scl2)
    scl = img.select("SCL")
    ok = scl.eq(codes[0])
    for code in codes[1:]:
        ok = ok.Or(scl.eq(code))
    return img.updateMask(ok)


def scale_reflectance(img):
    return img.select(RAW_BANDS).divide(10000).copyProperties(img, ["system:time_start"])


def add_indices(img):
    ndvi = img.normalizedDifference(["B8", "B4"]).rename("NDVI")
    ndwi = img.normalizedDifference(["B3", "B8"]).rename("NDWI")
    mndwi = img.normalizedDifference(["B3", "B11"]).rename("MNDWI")
    return img.addBands([ndvi, ndwi, mndwi])


def _dry_season_dates(year):
    return f"{year}-{DRY_MONTHS[0]:02d}-01", f"{year}-{DRY_MONTHS[1] + 1:02d}-01"


def dry_season_composite(year, region=None, bounds=None, scl_keep=None, include_scl2=False):
    """Cloud-masked (SCL) Jan-Apr Sentinel-2 median with NDVI/NDWI/MNDWI, clipped to region."""
    resolved_bounds = resolve_aoi_bounds(bounds)
    codes = resolve_scl_keep(scl_keep=scl_keep, include_scl2=include_scl2)
    region = region or aoi_geometry(resolved_bounds)
    start, end = _dry_season_dates(year)
    scl_mapper = mask_scl if codes == SCL_KEEP else (lambda img: mask_scl(img, scl_keep=codes))
    col = (
        ee.ImageCollection(S2_COLLECTION)
        .filterBounds(region)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MAX_CLOUD_PCT))
        .map(scl_mapper)
        .map(scale_reflectance)
        .map(add_indices)
    )
    return col.median().clip(region).set({
        "year": year,
        "aoi": str(resolved_bounds),
        "scl_keep": str(codes),
    })


def mask_s1_edges(img):
    """Mask Sentinel-1 border-noise pixels (VV <= -30 dB) and extreme swath-edge angles."""
    angle = img.select("angle")
    ok = (
        img.select("VV").gt(S1_MIN_VV_DB)
        .And(angle.gt(S1_ANGLE_BOUNDS[0]))
        .And(angle.lt(S1_ANGLE_BOUNDS[1]))
    )
    return img.updateMask(ok)


def dry_season_s1_composite(year, region=None, orbit_pass=None, mask_edges=True,
                            bounds=None, relative_orbit=None):
    """Jan-Apr Sentinel-1 IW VV/VH median composite (dB) from COPERNICUS/S1_GRD, clipped to region."""
    if orbit_pass is not None and orbit_pass not in S1_ORBITS:
        raise ValueError(f"orbit_pass must be one of {S1_ORBITS} or None, got {orbit_pass!r}")
    if relative_orbit is not None:
        if isinstance(relative_orbit, bool) or not isinstance(relative_orbit, int) or relative_orbit <= 0:
            raise ValueError(f"relative_orbit must be a positive integer or None, got {relative_orbit!r}")
    resolved_bounds = resolve_aoi_bounds(bounds)
    region = region or aoi_geometry(resolved_bounds)
    start, end = _dry_season_dates(year)
    col = (
        ee.ImageCollection(S1_COLLECTION)
        .filterBounds(region)
        .filterDate(start, end)
        .filter(ee.Filter.eq("instrumentMode", S1_MODE))
        .filter(ee.Filter.eq("resolution_meters", SCALE_M))
    )
    for pol in S1_BANDS:
        col = col.filter(ee.Filter.listContains("transmitterReceiverPolarisation", pol))
    if orbit_pass is not None:
        col = col.filter(ee.Filter.eq("orbitProperties_pass", orbit_pass))
    if relative_orbit is not None:
        col = col.filter(ee.Filter.eq("relativeOrbitNumber_start", relative_orbit))
    if mask_edges:
        col = col.map(mask_s1_edges)
    return col.select(S1_BANDS).median().clip(region).set({
        "year": year,
        "aoi": str(resolved_bounds),
        "sensor": "S1",
    })


def otsu_threshold(counts, centers):
    """Otsu threshold from a histogram (pure python). Pixels > threshold are water-class."""
    counts_f = [float(c) for c in counts]
    centers_f = [float(x) for x in centers]
    if len(counts_f) != len(centers_f):
        raise ValueError(f"counts length ({len(counts_f)}) != centers length ({len(centers_f)})")
    if not counts_f:
        raise ValueError("empty histogram")
    if any(not math.isfinite(c) or c < 0 for c in counts_f):
        raise ValueError("counts must be finite and non-negative")
    if any(not math.isfinite(x) for x in centers_f):
        raise ValueError("centers must be finite")
    total = sum(counts_f)
    if total == 0:
        raise ValueError("empty histogram")
    nonzero = [x for c, x in zip(counts_f, centers_f) if c > 0]
    if len(nonzero) == 1:
        return nonzero[0]
    sum_all = sum(c * x for c, x in zip(counts_f, centers_f))
    w0 = 0.0
    sum0 = 0.0
    best, best_xs = -1.0, []
    for c, x in zip(counts_f, centers_f):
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
            best, best_xs = between, [x]
        elif between == best:
            best_xs.append(x)
    return sum(best_xs) / len(best_xs) if best_xs else nonzero[0]


def water_mask_otsu(index_img, band="MNDWI", region=None, buckets=256, bounds=None):
    """Otsu-threshold an index band over region. Returns (water_mask_image, threshold_float)."""
    region = region or aoi_geometry(bounds)
    info = (
        index_img.select(band)
        .reduceRegion(
            reducer=ee.Reducer.histogram(buckets),
            geometry=region,
            scale=SCALE_M,
            maxPixels=1e9,
        )
        .getInfo()
    )
    hist = info.get(band) if isinstance(info, dict) else None
    if not hist or "histogram" not in hist or "bucketMeans" not in hist:
        raise ValueError(f"Empty or invalid histogram for band {band!r}: {hist!r}")
    thr = otsu_threshold(hist["histogram"], hist["bucketMeans"])
    return index_img.select(band).gt(thr).rename("water"), thr


def save_rgb_preview(image, out_path, region=None, bands=("B4", "B3", "B2"),
                     min_val=0.0, max_val=0.3, dimensions=1024, bounds=None):
    """Render an RGB PNG preview from an Earth Engine image via getThumbURL."""
    region = region or aoi_geometry(bounds)
    url = image.visualize(bands=list(bands), min=min_val, max=max_val).getThumbURL(
        {"region": region, "dimensions": int(dimensions), "format": "png"}
    )
    if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
        raise ValueError(f"Unexpected preview URL scheme: {url!r}")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as resp:
        out.write_bytes(resp.read())
    return out


def tiles(deg, bounds=None):
    """Split AOI bounds into a grid of rectangles no larger than deg x deg."""
    deg = float(deg)
    if not math.isfinite(deg) or deg <= 0:
        raise ValueError(f"deg must be finite and > 0, got {deg!r}")
    lo, la, lo2, la2 = resolve_aoi_bounds(bounds)
    nx = max(1, math.ceil((lo2 - lo - 1e-9) / deg))
    ny = max(1, math.ceil((la2 - la - 1e-9) / deg))
    out = []
    for i in range(nx):
        x0 = lo + i * deg
        if i > 0 and x0 >= lo2 - 1e-9:
            break
        x1 = min(lo + (i + 1) * deg, lo2)
        for j in range(ny):
            y0 = la + j * deg
            if j > 0 and y0 >= la2 - 1e-9:
                break
            y1 = min(la + (j + 1) * deg, la2)
            out.append((x0, y0, x1, y1))
    return out


def _require_nonempty_image(img, label="composite"):
    if int(img.bandNames().size().getInfo()) == 0:
        raise ValueError(f"{label} has no bands (empty ImageCollection or all images filtered)")
    return img


def _export_image_tiles(img, prefix, tile_deg, folder, nodata=EXPORT_NODATA, bounds=None):
    unmasked = img.unmask(nodata, False)
    tasks = []
    for i, (x0, y0, x1, y1) in enumerate(tiles(tile_deg, bounds=bounds)):
        geom = ee.Geometry.Rectangle([x0, y0, x1, y1])
        name = f"{prefix}_tile{i:02d}"
        task = ee.batch.Export.image.toDrive(
            image=unmasked.clip(geom),
            description=name,
            folder=folder,
            fileNamePrefix=name,
            region=geom,
            scale=SCALE_M,
            crs=CRS,
            maxPixels=1e9,
            fileFormat="GeoTIFF",
            formatOptions={"noData": nodata},
        )
        task.start()
        tasks.append(task)
    return tasks


def export_year_tiles(year, tile_deg=0.05, folder="CEMT_composites", sensor="s2", orbit_pass=None,
                      nodata=EXPORT_NODATA, bounds=None, scl_keep=None, include_scl2=False,
                      relative_orbit=None):
    """Start tiled Google Drive exports for Sentinel-2 ('s2'), Sentinel-1 ('s1'), or 'both'."""
    if sensor not in ("s2", "s1", "both"):
        raise ValueError(f"sensor must be 's2', 's1', or 'both', got {sensor!r}")
    tasks = []
    if sensor in ("s2", "both"):
        s2_kwargs = {}
        if bounds is not None:
            s2_kwargs["bounds"] = bounds
        if scl_keep is not None:
            s2_kwargs["scl_keep"] = scl_keep
        if include_scl2:
            s2_kwargs["include_scl2"] = True
        comp_s2 = _require_nonempty_image(dry_season_composite(year, **s2_kwargs), f"Sentinel-2 {year}")
        comp_s2 = comp_s2.select(EXPORT_BANDS).toFloat()
        tasks.extend(_export_image_tiles(comp_s2, f"s2_dry_{year}", tile_deg, folder, nodata=nodata, bounds=bounds))
    if sensor in ("s1", "both"):
        s1_kwargs = {"orbit_pass": orbit_pass}
        if bounds is not None:
            s1_kwargs["bounds"] = bounds
        if relative_orbit is not None:
            s1_kwargs["relative_orbit"] = relative_orbit
        comp_s1 = _require_nonempty_image(
            dry_season_s1_composite(year, **s1_kwargs), f"Sentinel-1 {year}"
        )
        comp_s1 = comp_s1.select(S1_BANDS).toFloat()
        tasks.extend(_export_image_tiles(comp_s1, f"s1_dry_{year}", tile_deg, folder, nodata=nodata, bounds=bounds))
    return tasks


def _self_check():
    import tempfile
    from pathlib import Path
    from unittest.mock import patch

    def nd(a, b):
        return 0.0 if (a + b) == 0 else (a - b) / (a + b)

    assert abs(nd(0.5, 0.1) - 0.4 / 0.6) < 1e-12  # NDVI-style formula
    assert nd(0.0, 0.0) == 0.0  # zero-denominator guard
    assert abs(nd(0.3, 0.1) - 0.5) < 1e-12  # MNDWI water-like: green > SWIR
    # bimodal histogram: low mode (x=0,1) and high mode (x=4,5); threshold must separate them
    thr = otsu_threshold([10, 10, 0, 0, 10, 10], [0, 1, 2, 3, 4, 5])
    assert 1 <= thr < 4, thr
    assert AOI_BOUNDS == (82.2, 16.7, 82.4, 16.9)
    assert CORINGA_EXPANDED_AOI_BOUNDS == (82.15, 16.50, 82.40, 17.02)
    assert len(tiles(0.05)) == 16  # 0.2 x 0.2 deg default AOI in 0.05 deg tiles
    assert len(tiles(0.05, bounds=CORINGA_EXPANDED_AOI_BOUNDS)) == 55  # 0.25 x 0.52 deg expanded AOI
    assert SCL_KEEP == (4, 5, 6, 7)
    assert resolve_scl_keep(include_scl2=True) == (2, 4, 5, 6, 7)
    assert _dry_season_dates(2021) == ("2021-01-01", "2021-05-01")
    assert RAW_BANDS == ["B2", "B3", "B4", "B8", "B11"], RAW_BANDS
    assert S1_COLLECTION == "COPERNICUS/S1_GRD" and S1_BANDS == ["VV", "VH"]
    try:
        dry_season_s1_composite(2021, orbit_pass="INVALID")
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for invalid orbit_pass")

    class _FakeDict:
        def __init__(self, payload):
            self._payload = payload

        def get(self, _key):
            raise AssertionError("Should call .getInfo() on reduceRegion dict, not server .get()")

        def getInfo(self):
            return self._payload

    class _FakeBandImg:
        def __init__(self, payload):
            self._payload = payload

        def reduceRegion(self, **_kwargs):
            return _FakeDict(self._payload)

        def gt(self, _thr):
            return self

        def rename(self, _name):
            return self

    class _FakeComposite:
        def __init__(self, payload=None):
            self._payload = payload
            self.vis_calls = []
            self.thumb_calls = []

        def select(self, _band):
            return _FakeBandImg(self._payload)

        def visualize(self, **kwargs):
            self.vis_calls.append(kwargs)
            return self

        def getThumbURL(self, params):
            self.thumb_calls.append(params)
            return "https://example.invalid/rgb.png"

    class _FakeEE:
        class Reducer:
            @staticmethod
            def histogram(buckets):
                return ("hist", buckets)

    orig_ee = globals()["ee"]
    try:
        globals()["ee"] = _FakeEE
        for bad in ({}, {"MNDWI": None}, None):
            try:
                water_mask_otsu(_FakeComposite(bad), band="MNDWI", region="R")
            except ValueError:
                pass
            else:
                raise AssertionError(f"Expected ValueError for histogram payload {bad!r}")

        class _FakeResp:
            def __init__(self, data):
                self._data = data

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return self._data

        comp = _FakeComposite()
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "sub" / "rgb_2021.png"
            with patch("urllib.request.urlopen", return_value=_FakeResp(b"\x89PNG\r\n\x1a\n")):
                saved = save_rgb_preview(comp, out_file, region="R")
            assert Path(saved) == out_file and out_file.read_bytes().startswith(b"\x89PNG")
            assert comp.vis_calls == [{"bands": ["B4", "B3", "B2"], "min": 0.0, "max": 0.3}]
            assert comp.thumb_calls == [{"region": "R", "dimensions": 1024, "format": "png"}]
    finally:
        globals()["ee"] = orig_ee

    print("self-check OK")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-check", action="store_true", help="run pure-python checks (no GEE auth)")
    p.add_argument("--years", type=int, nargs="+", default=list(range(2018, 2026)),
                   help="single year, or 'start end' range when two values given")
    aoi_group = p.add_mutually_exclusive_group()
    aoi_group.add_argument(
        "--aoi",
        choices=("default", "current", "expanded", "coringa_expanded"),
        default="default",
        help="AOI preset: 'default'/'current'=(82.2,16.7,82.4,16.9) or 'expanded'/'coringa_expanded'=(82.15,16.50,82.40,17.02)",
    )
    aoi_group.add_argument(
        "--aoi-bounds",
        type=float,
        nargs=4,
        metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"),
        default=None,
        help="custom EPSG:4326 AOI bounds (overrides --aoi)",
    )
    p.add_argument(
        "--include-scl2",
        action="store_true",
        help="include SCL=2 (Dark Area Pixels) to retain PB 02.12 (2018-2021) dark coastal water",
    )
    p.add_argument("--export", action="store_true", help="start Drive export tasks")
    p.add_argument("--sensor", choices=("s2", "s1", "both"), default="s2",
                   help="sensor to export when --export is set (default: s2)")
    p.add_argument("--orbit", choices=S1_ORBITS, default=None,
                   help="optional Sentinel-1 orbit pass filter")
    p.add_argument("--relative-orbit", type=int, default=None,
                   help="optional Sentinel-1 relative orbit number filter (e.g. 19)")
    p.add_argument("--tile-deg", type=float, default=0.05)
    p.add_argument("--folder", default="CEMT_composites")
    p.add_argument("--water-threshold", action="store_true", help="print Otsu MNDWI threshold per year")
    p.add_argument("--rgb-preview", action="store_true", help="save RGB PNG preview per year")
    p.add_argument("--preview-dir", default="data", help="directory for --rgb-preview PNGs")
    p.add_argument(
        "--project",
        default=None,
        help="Google Cloud project ID for Earth Engine (otherwise uses 'earthengine set_project <PROJECT_ID>')",
    )
    args = p.parse_args(argv)

    if args.self_check:
        _self_check()
        return

    if len(args.years) == 2:
        if args.years[0] > args.years[1]:
            p.error(f"--years start ({args.years[0]}) must be <= end ({args.years[1]})")
        years = list(range(args.years[0], args.years[1] + 1))
    else:
        years = args.years

    try:
        resolved_bounds = resolve_aoi_bounds(args.aoi_bounds if args.aoi_bounds is not None else args.aoi)
    except ValueError as exc:
        p.error(str(exc))
    bounds_arg = None if resolved_bounds == AOI_BOUNDS else resolved_bounds

    try:
        initialize_ee(project=args.project)
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    for y in years:
        if args.water_threshold or args.rgb_preview:
            s2_kwargs = {}
            if bounds_arg is not None:
                s2_kwargs["bounds"] = bounds_arg
            if args.include_scl2:
                s2_kwargs["include_scl2"] = True
            comp = _require_nonempty_image(dry_season_composite(y, **s2_kwargs), f"Sentinel-2 {y}")
            if args.water_threshold:
                wm_kwargs = {"bounds": bounds_arg} if bounds_arg is not None else {}
                _, thr = water_mask_otsu(comp, "MNDWI", **wm_kwargs)
                print(f"{y} MNDWI Otsu threshold: {thr:.4f}")
            if args.rgb_preview:
                rgb_kwargs = {"bounds": bounds_arg} if bounds_arg is not None else {}
                out = save_rgb_preview(comp, Path(args.preview_dir) / f"rgb_{y}.png", **rgb_kwargs)
                print(f"{y} RGB preview -> {out}")
        if args.export:
            exp_kwargs = {"sensor": args.sensor, "orbit_pass": args.orbit}
            if bounds_arg is not None:
                exp_kwargs["bounds"] = bounds_arg
            if args.include_scl2:
                exp_kwargs["include_scl2"] = True
            if args.relative_orbit is not None:
                exp_kwargs["relative_orbit"] = args.relative_orbit
            tasks = export_year_tiles(y, args.tile_deg, args.folder, **exp_kwargs)
            print(f"{y}: started {len(tasks)} {args.sensor} export tasks -> Drive/{args.folder}")


if __name__ == "__main__":
    main()
