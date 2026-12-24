"""Regression tests covering real bugs and core contracts across src/ and dashboard/."""

import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import torch
from rasterio.transform import Affine
from shapely.geometry import LineString
from streamlit.testing.v1 import AppTest

from src import gee_composites, mangrove, metrics, shoreline, unet

APP_PATH = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")


class ShorelineTests(unittest.TestCase):
    def test_nodata_and_nan_do_not_draw_false_shoreline_contours(self):
        # 10x10 ocean (1) on right cols>=5, land (0) on left cols<5, with nodata cloud hole in ocean.
        tr = Affine(10.0, 0.0, 600000.0, 0.0, -10.0, 1860000.0)
        arr = np.zeros((10, 10), dtype=np.float32)
        arr[:, 5:] = 1.0
        arr[3:6, 7:9] = -9999.0  # nodata cloud gap entirely inside water

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "mask.tif"
            with rasterio.open(
                p, "w", driver="GTiff", height=10, width=10, count=1,
                dtype="float32", nodata=-9999.0, transform=tr, crs="EPSG:32644",
            ) as dst:
                dst.write(arr, 1)

            mask, loaded_tr, crs = shoreline.load_water_mask(p)
            self.assertTrue(np.ma.isMaskedArray(mask))
            mls = shoreline.extract_shoreline(mask, loaded_tr)
            # Only the true coastline at col=5 should exist (no closed contour around the nodata hole).
            self.assertEqual(len(mls.geoms), 1)
            xs = np.array([c[0] for c in mls.geoms[0].coords])
            self.assertTrue(np.allclose(xs, 600050.0))

    def test_geographic_crs_rejected(self):
        tr = Affine(0.001, 0.0, 82.2, 0.0, -0.001, 16.9)
        mask = np.zeros((10, 10), dtype=bool)
        mask[:, 5:] = True
        baseline = LineString([(82.202, 16.892), (82.202, 16.898)])

        with self.assertRaises(ValueError):
            shoreline.make_transects(baseline, spacing=50.0, crs="EPSG:4326")
        with self.assertRaises(ValueError):
            shoreline.shoreline_change({2020: (mask, tr, "EPSG:4326")}, baseline)

        gdf_base = gpd.GeoDataFrame(geometry=[baseline], crs="EPSG:4326")
        with self.assertRaises(ValueError):
            shoreline.shoreline_change({2020: (mask, tr, None)}, gdf_base)


class MangroveTests(unittest.TestCase):
    def test_compare_masks_invariant_when_cloud_masks_differ(self):
        tr = Affine(10.0, 0.0, 600000.0, 0.0, -10.0, 1860000.0)
        mb = np.zeros((10, 10), dtype=bool)
        ma = np.zeros((10, 10), dtype=bool)
        mb[0:5, 0:4] = True  # 20 px = 0.20 ha
        ma[0:5, 0:4] = True
        ma[5:7, 0:2] = True  # 4 px gain = 0.04 ha
        valid_b = np.ones((10, 10), dtype=bool)
        valid_a = np.ones((10, 10), dtype=bool)
        valid_a[0:2, 0:4] = False  # 8 px clouded out in year 2

        cmp = mangrove.compare_masks(mb, ma, tr, crs="EPSG:32644", valid_before=valid_b, valid_after=valid_a)
        self.assertAlmostEqual(cmp["area_after_ha"] - cmp["area_before_ha"], cmp["net_change_ha"], places=9)
        self.assertAlmostEqual(cmp["gain_ha"] - cmp["loss_ha"], cmp["net_change_ha"], places=9)
        self.assertAlmostEqual(cmp["gain_ha"], 0.04, places=9)
        self.assertAlmostEqual(cmp["loss_ha"], 0.0, places=9)

    def test_net_change_common_mask_consistent_when_cloud_masks_differ(self):
        tr = Affine(10.0, 0.0, 600000.0, 0.0, -10.0, 1860000.0)
        shape = (40, 40)
        rasters = {}
        cloud = {2020: None, 2021: (slice(10, 12), slice(20, 30)), 2022: (slice(14, 16), slice(20, 30))}
        for yr in (2020, 2021, 2022):
            ndvi = np.full(shape, 0.10, dtype=np.float32)
            mndwi = np.full(shape, -0.05, dtype=np.float32)
            ndvi[:, 30:] = -0.3
            mndwi[:, 30:] = 0.60
            ndvi[10:20, 20:30] = 0.70
            mndwi[10:20, 20:30] = -0.40
            valid = np.ones(shape, dtype=bool)
            if cloud[yr] is not None:
                valid[cloud[yr]] = False
            ndvi[~valid] = np.nan
            mndwi[~valid] = np.nan
            rasters[yr] = ({"NDVI": ndvi, "MNDWI": mndwi, "valid": valid}, tr, "EPSG:32644")
        res = mangrove.analyze_mangroves(rasters, strip_width_m=200.0, mndwi_threshold=0.0)
        yr_df = res.yearly.set_index("year")
        # Common-mask area is consistent with common-mask net change for every year pair.
        for y0, y1 in ((2020, 2021), (2021, 2022)):
            self.assertAlmostEqual(yr_df.loc[y1, "area_common_ha"] - yr_df.loc[y0, "area_common_ha"],
                                   yr_df.loc[y1, "net_change_common_ha"], places=9)
        total = yr_df.loc[2021, "net_change_common_ha"] + yr_df.loc[2022, "net_change_common_ha"]
        self.assertAlmostEqual(total, yr_df.loc[2022, "area_common_ha"] - yr_df.loc[2020, "area_common_ha"], places=9)
        self.assertAlmostEqual(res.summary["net_change_common_ha"], total, places=9)
        # Per-pair columns use different valid masks, so the year-to-year area difference can differ.
        self.assertNotAlmostEqual(yr_df.loc[2021, "area_ha"] - yr_df.loc[2020, "area_ha"],
                                  yr_df.loc[2021, "net_change_ha"], places=6)

    def test_shared_water_threshold_prevents_interannual_drift(self):
        tr = Affine(10.0, 0.0, 600000.0, 0.0, -10.0, 1860000.0)
        shape = (40, 40)
        # Water on right (MNDWI=+0.5), constant mudflat in middle (MNDWI shifts slightly 0.0->0.05),
        # mangrove patch (NDVI=0.7, MNDWI=-0.4) staying identical across both years.
        rasters = {}
        for yr, mud_mndwi in ((2020, -0.05), (2021, 0.05)):
            ndvi = np.full(shape, 0.10, dtype=np.float32)
            mndwi = np.full(shape, mud_mndwi, dtype=np.float32)
            ndvi[:, 30:] = -0.3
            mndwi[:, 30:] = 0.60
            ndvi[10:20, 20:30] = 0.70
            mndwi[10:20, 20:30] = -0.40
            rasters[yr] = ({"NDVI": ndvi, "MNDWI": mndwi}, tr, "EPSG:32644")

        res = mangrove.analyze_mangroves(rasters, strip_width_m=200.0)
        thrs = res.yearly["water_threshold"].tolist()
        self.assertEqual(thrs[0], thrs[1])
        self.assertAlmostEqual(res.summary["loss_ha"], 0.0, places=9)
        self.assertAlmostEqual(res.summary["gain_ha"], 0.0, places=9)


class TunedMangroveMaskTests(unittest.TestCase):
    def test_defaults_match_default_mask_and_constraints_only_remove(self):
        ndvi = np.full((12, 12), 0.6, dtype=np.float32)
        ndvi[0, 0] = 0.2                        # below NDVI threshold
        mndwi = np.full((12, 12), -0.3, dtype=np.float32)
        water = np.zeros((12, 12), dtype=bool)
        water[:, 11] = True                     # water column on the right
        strip = np.ones((12, 12), dtype=bool)
        valid = np.ones((12, 12), dtype=bool)
        ndmi = np.full((12, 12), 0.1, dtype=np.float32)
        ndmi[:, :3] = -0.5                      # dry block (e.g. crops) on the left
        dist = mangrove.water_distance_m(water, Affine(10, 0, 0, 0, -10, 0), crs=None)

        default = mangrove.extract_mangrove_mask(ndvi, mndwi, strip, valid=valid, water_mask=water)
        tuned0 = mangrove.extract_mangrove_mask_tuned(ndvi, mndwi, strip, valid=valid, water_mask=water)
        np.testing.assert_array_equal(default, tuned0)

        tuned = mangrove.extract_mangrove_mask_tuned(
            ndvi, mndwi, strip, valid=valid, water_mask=water,
            ndmi=ndmi, ndmi_threshold=0.0, water_distance=dist, dist_max_m=30.0)
        self.assertFalse(np.any(tuned & ~default))            # constraints never add pixels
        self.assertFalse(tuned[:, :3].any())                  # NDMI floor removed the dry block
        self.assertTrue(tuned[5, 8])                          # 30 m from water: kept
        self.assertFalse(tuned[5, 7])                         # 40 m from water: removed by cap

        # Opening and min-patch remove an isolated single pixel.
        iso = np.zeros((12, 12), dtype=bool)
        iso[9, 9] = True
        iso[1:6, 1:6] = True
        cleaned = mangrove.extract_mangrove_mask_tuned(
            np.where(iso, 0.6, 0.0).astype(np.float32), mndwi, strip, valid=valid,
            water_mask=water, min_patch_pixels=4)
        self.assertFalse(cleaned[9, 9])
        self.assertTrue(cleaned[3, 3])

    def test_missing_auxiliary_array_raises(self):
        ones = np.ones((4, 4), dtype=bool)
        arr = np.full((4, 4), 0.6, dtype=np.float32)
        with self.assertRaises(ValueError):
            mangrove.extract_mangrove_mask_tuned(arr, arr, ones, valid=ones, water_mask=~ones,
                                                 ndmi_threshold=0.1)


class GeeAndUnetTests(unittest.TestCase):
    def test_gee_export_sets_nodata_and_guards_empty_image(self):
        calls = {"unmask": [], "export": [], "tasks": 0}

        class _FakeTask:
            def start(self):
                calls["tasks"] += 1

        class _FakeImg:
            def __init__(self, nbands=8):
                self._nbands = nbands

            def bandNames(self):
                class _Sz:
                    def __init__(self, n):
                        self._n = n

                    def size(self):
                        return self

                    def getInfo(self):
                        return self._n

                return _Sz(self._nbands)

            def select(self, _bands):
                return self

            def toFloat(self):
                return self

            def unmask(self, value=None, sameFootprint=None):
                calls["unmask"].append((value, sameFootprint))
                return self

            def clip(self, _geom):
                return self

        class _FakeEE:
            class Geometry:
                @staticmethod
                def Rectangle(coords):
                    return coords

            class batch:
                class Export:
                    class image:
                        @staticmethod
                        def toDrive(**kwargs):
                            calls["export"].append(kwargs)
                            return _FakeTask()

        with patch.object(gee_composites, "ee", _FakeEE), \
             patch.object(gee_composites, "dry_season_composite", return_value=_FakeImg(8)):
            tasks = gee_composites.export_year_tiles(2021, tile_deg=0.2, sensor="s2")
            self.assertEqual(len(tasks), 1)
            self.assertEqual(calls["unmask"], [(gee_composites.EXPORT_NODATA, False)])
            self.assertEqual(calls["export"][0]["fileFormat"], "GeoTIFF")
            self.assertEqual(calls["export"][0]["formatOptions"], {"noData": gee_composites.EXPORT_NODATA})

        with patch.object(gee_composites, "ee", _FakeEE), \
             patch.object(gee_composites, "dry_season_composite", return_value=_FakeImg(0)):
            with self.assertRaises(ValueError):
                gee_composites.export_year_tiles(2021, tile_deg=0.2, sensor="s2")

    def test_gee_expanded_aoi_bounds_and_tiles_backwards_compatible(self):
        self.assertEqual(gee_composites.AOI_BOUNDS, (82.2, 16.7, 82.4, 16.9))
        self.assertEqual(gee_composites.CORINGA_EXPANDED_AOI_BOUNDS, (82.15, 16.50, 82.40, 17.02))
        self.assertEqual(gee_composites.resolve_aoi_bounds(), gee_composites.AOI_BOUNDS)
        self.assertEqual(gee_composites.resolve_aoi_bounds("expanded"), gee_composites.CORINGA_EXPANDED_AOI_BOUNDS)
        self.assertEqual(
            gee_composites.resolve_aoi_bounds("coringa_expanded"),
            gee_composites.CORINGA_EXPANDED_AOI_BOUNDS,
        )

        default_tiles = gee_composites.tiles(0.05)
        expanded_tiles = gee_composites.tiles(0.05, bounds=gee_composites.CORINGA_EXPANDED_AOI_BOUNDS)
        self.assertEqual(len(default_tiles), 16)
        self.assertEqual(len(expanded_tiles), 55)
        self.assertAlmostEqual(min(t[0] for t in expanded_tiles), 82.15, places=9)
        self.assertAlmostEqual(min(t[1] for t in expanded_tiles), 16.50, places=9)
        self.assertAlmostEqual(max(t[2] for t in expanded_tiles), 82.40, places=9)
        self.assertAlmostEqual(max(t[3] for t in expanded_tiles), 17.02, places=9)

        for bad in ("unknown_aoi", (82.4, 16.5, 82.15, 17.02), (82.15, 17.02, 82.40, 16.50),
                    (82.15, 16.50, 82.40), (82.15, 16.50, float("nan"), 17.02), (-181.0, 16.5, 82.4, 17.0)):
            with self.assertRaises(ValueError):
                gee_composites.resolve_aoi_bounds(bad)

        exported_regions = []

        class _FakeTask:
            def start(self):
                pass

        class _FakeImg:
            def bandNames(self):
                class _Sz:
                    def size(self):
                        return self

                    def getInfo(self):
                        return 8

                return _Sz()

            def select(self, _bands):
                return self

            def toFloat(self):
                return self

            def unmask(self, value=None, sameFootprint=None):
                return self

            def clip(self, _geom):
                return self

        class _FakeEE:
            class Geometry:
                @staticmethod
                def Rectangle(coords):
                    return coords

            class batch:
                class Export:
                    class image:
                        @staticmethod
                        def toDrive(**kwargs):
                            exported_regions.append(kwargs["region"])
                            return _FakeTask()

        with patch.object(gee_composites, "ee", _FakeEE), \
             patch.object(gee_composites, "dry_season_composite", return_value=_FakeImg()):
            tasks = gee_composites.export_year_tiles(
                2019, tile_deg=0.05, sensor="s2", bounds="expanded", include_scl2=True
            )
            self.assertEqual(len(tasks), 55)
            self.assertEqual(len(exported_regions), 55)

    def test_gee_scl2_option_and_composite_parity(self):
        self.assertEqual(gee_composites.SCL_KEEP, (4, 5, 6, 7))
        self.assertEqual(gee_composites.resolve_scl_keep(), (4, 5, 6, 7))
        self.assertEqual(gee_composites.resolve_scl_keep(include_scl2=True), (2, 4, 5, 6, 7))
        self.assertEqual(gee_composites.resolve_scl_keep((4, 6), include_scl2=True), (2, 4, 6))
        for bad in ([], (12,), (4.5,), (True,), "24567"):
            with self.assertRaises(ValueError):
                gee_composites.resolve_scl_keep(bad)

        seen_eqs = []
        col_calls = {"bounds": [], "filters": [], "sets": []}

        class _FakeMask:
            def __init__(self, code):
                self.codes = [code]

            def Or(self, other):
                self.codes.extend(other.codes)
                return self

            def And(self, other):
                return self

        class _FakeImg:
            def __init__(self):
                self.masked_codes = None

            def select(self, band):
                if band == "SCL":
                    class _Scl:
                        def eq(self, code):
                            seen_eqs.append(code)
                            return _FakeMask(code)

                    return _Scl()
                return self

            def updateMask(self, mask):
                self.masked_codes = list(mask.codes)
                return self

            def divide(self, _val):
                return self

            def copyProperties(self, _img, _props):
                return self

            def normalizedDifference(self, _bands):
                return self

            def rename(self, _name):
                return self

            def addBands(self, _bands):
                return self

        class _FakeCollection:
            def __init__(self, cid):
                self.cid = cid

            def filterBounds(self, region):
                col_calls["bounds"].append((self.cid, region))
                return self

            def filterDate(self, start, end):
                col_calls["filters"].append(("date", start, end))
                return self

            def filter(self, flt):
                col_calls["filters"].append(flt)
                return self

            def map(self, fn):
                if fn is gee_composites.mask_scl or getattr(fn, "__name__", "") == "<lambda>":
                    fn(_FakeImg())
                return self

            def select(self, _bands):
                return self

            def median(self):
                return self

            def clip(self, _region):
                return self

            def set(self, props):
                col_calls["sets"].append(props)
                return self

        class _FakeEE:
            class Geometry:
                @staticmethod
                def Rectangle(coords):
                    return tuple(coords)

            class Filter:
                @staticmethod
                def lt(k, v):
                    return ("lt", k, v)

                @staticmethod
                def eq(k, v):
                    return ("eq", k, v)

                @staticmethod
                def listContains(k, v):
                    return ("listContains", k, v)

            @staticmethod
            def ImageCollection(cid):
                return _FakeCollection(cid)

        with patch.object(gee_composites, "ee", _FakeEE):
            seen_eqs.clear()
            img_default = gee_composites.dry_season_composite(2019)
            self.assertEqual(seen_eqs, [4, 5, 6, 7])
            self.assertEqual(col_calls["bounds"][-1][1], gee_composites.AOI_BOUNDS)

            seen_eqs.clear()
            img_exp = gee_composites.dry_season_composite(2019, bounds="expanded", include_scl2=True)
            self.assertEqual(seen_eqs, [2, 4, 5, 6, 7])
            self.assertEqual(col_calls["bounds"][-1][1], gee_composites.CORINGA_EXPANDED_AOI_BOUNDS)
            self.assertEqual(col_calls["sets"][-1]["scl_keep"], "(2, 4, 5, 6, 7)")
            self.assertIsNotNone(img_default)
            self.assertIsNotNone(img_exp)

            gee_composites.dry_season_s1_composite(
                2019, bounds="expanded", orbit_pass="DESCENDING", relative_orbit=19
            )
            self.assertIn(("eq", "relativeOrbitNumber_start", 19), col_calls["filters"])
            for bad_orb in (0, -1, True, "19"):
                with self.assertRaises(ValueError):
                    gee_composites.dry_season_s1_composite(2019, relative_orbit=bad_orb)

    def test_gee_initialize_ee_project_selection_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            cred_file = Path(tmp) / "credentials"

            class _FakeOAuth:
                @staticmethod
                def get_credentials_path():
                    return str(cred_file)

            init_calls = []

            class _FakeEE:
                oauth = _FakeOAuth

                @staticmethod
                def Initialize(project=None):
                    init_calls.append(project)
                    if project == "fail-proj":
                        raise RuntimeError("API disabled")
                    if project is None and not cred_file.exists():
                        raise RuntimeError("No project registered")
                    if project is None and "project" not in cred_file.read_text(encoding="utf-8"):
                        raise RuntimeError("No project registered")

            with patch.object(gee_composites, "ee", _FakeEE), \
                 patch.dict(os.environ, {}, clear=False):
                os.environ.pop("EE_PROJECT", None)

                # Explicit --project / initialize_ee(project=...)
                used = gee_composites.initialize_ee(project="explicit-proj")
                self.assertEqual(used, "explicit-proj")
                self.assertEqual(init_calls[-1], "explicit-proj")

                # Missing project in both arg and credentials raises actionable guidance
                with self.assertRaises(RuntimeError) as ctx:
                    gee_composites.initialize_ee()
                self.assertIn("earthengine set_project", str(ctx.exception))
                self.assertIn("--project", str(ctx.exception))

                # Stored `earthengine set_project <PROJECT_ID>` succeeds with project=None
                cred_file.write_text('{"project": "saved-proj"}', encoding="utf-8")
                used_saved = gee_composites.initialize_ee()
                self.assertEqual(used_saved, "saved-proj")
                self.assertIsNone(init_calls[-1])

                # Explicit project failure reports the project ID
                with self.assertRaises(RuntimeError) as ctx_bad:
                    gee_composites.initialize_ee(project="fail-proj")
                self.assertIn("fail-proj", str(ctx_bad.exception))

                for bad_proj in ("", "   ", True):
                    with self.assertRaises(ValueError):
                        gee_composites.initialize_ee(project=bad_proj)

            with patch.object(gee_composites, "ee", None):
                with self.assertRaises(RuntimeError):
                    gee_composites.initialize_ee()

        # CLI routing for --aoi expanded, --include-scl2, and --project
        cli_calls = {}

        def _fake_init(project=None):
            cli_calls["project"] = project
            return project

        def _fake_s2(year, **kwargs):
            cli_calls["s2"] = (year, kwargs)
            return "FAKE_IMG"

        def _fake_nonempty(img, label="composite"):
            return img

        def _fake_otsu(img, band="MNDWI", **kwargs):
            cli_calls["otsu"] = (band, kwargs)
            return img, 0.08

        with patch.object(gee_composites, "initialize_ee", side_effect=_fake_init), \
             patch.object(gee_composites, "dry_season_composite", side_effect=_fake_s2), \
             patch.object(gee_composites, "_require_nonempty_image", side_effect=_fake_nonempty), \
             patch.object(gee_composites, "water_mask_otsu", side_effect=_fake_otsu):
            gee_composites.main([
                "--years", "2021",
                "--aoi", "expanded",
                "--include-scl2",
                "--project", "cli-proj",
                "--water-threshold",
            ])
        self.assertEqual(cli_calls["project"], "cli-proj")
        self.assertEqual(
            cli_calls["s2"],
            (2021, {"bounds": gee_composites.CORINGA_EXPANDED_AOI_BOUNDS, "include_scl2": True}),
        )
        self.assertEqual(
            cli_calls["otsu"],
            ("MNDWI", {"bounds": gee_composites.CORINGA_EXPANDED_AOI_BOUNDS}),
        )

    def test_unet_loads_8_band_geotiff_without_descriptions(self):
        tr = Affine(10.0, 0.0, 600000.0, 0.0, -10.0, 1860000.0)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "s2_8band_nodesc.tif"
            data = np.full((8, 16, 16), 0.25, dtype=np.float32)
            with rasterio.open(
                p, "w", driver="GTiff", height=16, width=16, count=8,
                dtype="float32", transform=tr, crs="EPSG:32644",
            ) as dst:
                dst.write(data)
            stack, valid = unet.load_unet_raster(p)
            self.assertEqual(stack.shape, (7, 16, 16))
            self.assertTrue(valid.all())

    def test_unet_binary_evaluation_keeps_both_classes(self):
        class _ConstModel(torch.nn.Module):
            def forward(self, x):
                return torch.full((x.size(0), 1, x.size(2), x.size(3)), -5.0)

        x = torch.zeros(1, 7, 2, 2)
        y = torch.tensor([[[[0.0, 1.0], [0.0, 1.0]]]])
        rep = unet.evaluate_segmentation(_ConstModel(), [(x, y)], device=torch.device("cpu"), classes=1)
        self.assertEqual(rep["confusion_array"].tolist(), [[2, 0], [2, 0]])
        self.assertAlmostEqual(rep["overall_accuracy"], 0.5, places=9)


class MetricsAndDashboardTests(unittest.TestCase):
    def test_metrics_spacing_in_metres_for_non_metre_crs(self):
        # EPSG:2263 uses US survey foot (~0.3048 m). A 10-foot shift = 3.048006 m.
        ref = LineString([(1000000.0, 200000.0), (1000000.0, 200328.084)])  # ~100 m
        pred = LineString([(1000010.0, 200000.0), (1000010.0, 200328.084)])
        base = LineString([(999900.0, 200010.0), (999900.0, 200310.0)])
        err_line = metrics.shoreline_error(pred, ref, sample_spacing=10.0, crs="EPSG:2263")
        err_tr = metrics.transect_shoreline_error(pred, ref, base, spacing=20.0, half_length=100.0, crs="EPSG:2263")
        # 100 m / 10 m spacing -> ~11 sample points per line (not ~33 ft points).
        self.assertLessEqual(err_line["n_pred_points"], 12)
        # 91.44 m baseline / 20 m spacing -> 5 transects (not 16 transects every 20 ft).
        self.assertEqual(err_tr["n_matched"], 5)
        self.assertAlmostEqual(err_tr["mae_m"], 3.048006, places=4)

    def test_metrics_requires_crs_so_spacing_is_never_guessed(self):
        ref = LineString([(0.0, 0.0), (0.0, 100.0)])
        pred = LineString([(10.0, 0.0), (10.0, 100.0)])
        with self.assertRaises(ValueError):
            metrics.shoreline_error(pred, ref, sample_spacing=10.0)
        with self.assertRaises(ValueError):
            metrics.transect_shoreline_error(pred, ref, ref, spacing=20.0, half_length=100.0)

    def test_dashboard_rejects_unprojected_utm_geojson_without_crs(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "transects.geojson"
            p.write_text(
                '{"type":"FeatureCollection","features":[{"type":"Feature",'
                '"properties":{"rate_m_yr":-1.5,"transect":0},'
                '"geometry":{"type":"LineString","coordinates":[[637000,1858000],[637500,1858000]]}}]}'
            )
            with patch.dict(os.environ, {"CEMT_DATA_DIR": tmp}):
                at = AppTest.from_file(APP_PATH).run(timeout=30)
                self.assertFalse(at.exception)
                self.assertEqual(len(at.error), 1)
                self.assertIn("outside WGS84 lat/lon bounds", at.error[0].value)

    def test_dashboard_mock_and_real_pipeline(self):
        orig_data_dir = os.environ.get("CEMT_DATA_DIR")
        with tempfile.TemporaryDirectory() as empty_tmp:
            with patch.dict(os.environ, {"CEMT_DATA_DIR": empty_tmp}):
                at_mock = AppTest.from_file(APP_PATH).run(timeout=30)
                self.assertFalse(at_mock.exception)
                self.assertTrue(any("MOCK DATA" in w.value for w in at_mock.warning))
            self.assertEqual(os.environ.get("CEMT_DATA_DIR"), orig_data_dir)

            # Verify nested patch.dict restores a pre-existing CEMT_DATA_DIR rather than popping it.
            with patch.dict(os.environ, {"CEMT_DATA_DIR": "/preexisting/cemt_data"}):
                with patch.dict(os.environ, {"CEMT_DATA_DIR": empty_tmp}):
                    self.assertEqual(os.environ.get("CEMT_DATA_DIR"), empty_tmp)
                self.assertEqual(os.environ.get("CEMT_DATA_DIR"), "/preexisting/cemt_data")
            self.assertEqual(os.environ.get("CEMT_DATA_DIR"), orig_data_dir)

        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"CEMT_DATA_DIR": tmp}):
                gdf = gpd.GeoDataFrame(
                    {"transect_id": [0], "lrr": [-1.2]},
                    geometry=[LineString([(637000, 1858000), (637500, 1858000)])],
                    crs="EPSG:32644",
                )
                gdf.to_file(Path(tmp) / "transects.geojson", driver="GeoJSON")
                pd.DataFrame({"year": [2020, 2022], "area_ha": [40.0, 35.0], "mean_ndvi": [0.7, 0.6]}).to_csv(
                    Path(tmp) / "mangrove.csv", index=False
                )
                at_real = AppTest.from_file(APP_PATH).run(timeout=30)
                self.assertFalse(at_real.exception)
                self.assertEqual(len(at_real.error), 0)
                self.assertEqual(len(at_real.warning), 0)
                app_metrics = {(m.label, m.value) for m in at_real.metric}
                for expected in (
                    ("Active Data Mode", "Real"),
                    ("Area 2020", "40.0 ha"),
                    ("Area 2022", "35.0 ha"),
                    ("Change", "-5.0 ha"),
                ):
                    self.assertIn(expected, app_metrics)
            self.assertEqual(os.environ.get("CEMT_DATA_DIR"), orig_data_dir)


    def test_dashboard_rate_outlier_toggle_and_median_kpi(self):
        from dashboard import data_loader as dl

        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"CEMT_DATA_DIR": tmp}):
                rates = [-1.0, -3.0, 2.0, -20.0]
                flags = [False, False, False, True]
                gdf = gpd.GeoDataFrame(
                    {"transect_id": list(range(4)), "lrr": rates, "rate_outlier": flags},
                    geometry=[LineString([(637000, 1858000 + 500 * i), (637500, 1858000 + 500 * i)]) for i in range(4)],
                    crs="EPSG:32644",
                )
                gdf.to_file(Path(tmp) / "transects.geojson", driver="GeoJSON")
                pd.DataFrame({"year": [2020, 2022], "area_ha": [40.0, 35.0], "mean_ndvi": [0.7, 0.6]}).to_csv(
                    Path(tmp) / "mangrove.csv", index=False
                )

                tr = dl.load_transects_geojson(Path(tmp) / "transects.geojson")
                self.assertEqual(tr["rate_outlier"].tolist(), flags)
                stats = dl.outlier_stats(tr)
                self.assertEqual(stats["n_outliers"], 1)
                self.assertAlmostEqual(stats["mean_excl_outliers_m_yr"], (-1.0 - 3.0 + 2.0) / 3)
                self.assertEqual(len(dl.hide_outlier_transects(tr)), 3)

                at = AppTest.from_file(APP_PATH).run(timeout=30)
                self.assertFalse(at.exception)
                self.assertEqual(len(at.error), 0)
                self.assertEqual(len(at.tabs), 4)
                labels = {m.label: m.value for m in at.metric}
                self.assertEqual(labels["Median Rate"], "-2.00 m/yr")
                self.assertEqual(labels["Mean Rate"], "-5.50 m/yr")
                self.assertTrue(any("Valid transects: **4** / 4" in c.value for c in at.caption))

                at.sidebar.checkbox[0].check().run(timeout=30)
                self.assertFalse(at.exception)
                self.assertEqual(len(at.error), 0)
                self.assertTrue(any("Valid transects: **3** / 3 (hiding 1 outliers)" in c.value for c in at.caption))
                labels = {m.label: m.value for m in at.metric}
                self.assertEqual(labels["Median Rate"], "-2.00 m/yr")

    def test_dashboard_preserves_rate_outlier_and_segment_with_safe_defaults(self):
        from dashboard import data_loader as dl
        from dashboard import map_view as mv

        # 1. Mock transects carry safe bool/str defaults and disable the outlier toggle.
        mock_tr = dl.mock_transects()
        self.assertIn("rate_outlier", mock_tr.columns)
        self.assertIn("segment", mock_tr.columns)
        self.assertEqual(mock_tr["rate_outlier"].dtype, bool)
        self.assertFalse(mock_tr["rate_outlier"].any())
        self.assertTrue(all(s == "" for s in mock_tr["segment"]))
        self.assertTrue(dl.summarize_segments(mock_tr).empty)

        orig_data_dir = os.environ.get("CEMT_DATA_DIR")
        with tempfile.TemporaryDirectory() as empty_tmp:
            with patch.dict(os.environ, {"CEMT_DATA_DIR": empty_tmp}):
                at_mock = AppTest.from_file(APP_PATH).run(timeout=30)
                self.assertFalse(at_mock.exception)
                self.assertTrue(at_mock.sidebar.checkbox[0].disabled)
        self.assertEqual(os.environ.get("CEMT_DATA_DIR"), orig_data_dir)

        # 2. Minimal GeoJSON without rate_outlier or segment gets safe defaults.
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"CEMT_DATA_DIR": tmp}):
                gdf_min = gpd.GeoDataFrame(
                    {"transect_id": [0, 1], "lrr": [-1.2, 0.8]},
                    geometry=[
                        LineString([(637000, 1858000), (637500, 1858000)]),
                        LineString([(637000, 1858500), (637500, 1858500)]),
                    ],
                    crs="EPSG:32644",
                )
                min_path = Path(tmp) / "transects.geojson"
                gdf_min.to_file(min_path, driver="GeoJSON")
                pd.DataFrame({"year": [2020, 2022], "area_ha": [40.0, 35.0]}).to_csv(
                    Path(tmp) / "mangrove.csv", index=False
                )
                tr_min = dl.load_transects_geojson(min_path)
                self.assertEqual(tr_min["rate_outlier"].tolist(), [False, False])
                self.assertEqual(tr_min["rate_outlier"].dtype, bool)
                self.assertEqual(tr_min["segment"].tolist(), ["", ""])
                self.assertTrue(dl.summarize_segments(tr_min).empty)

                at_min = AppTest.from_file(APP_PATH).run(timeout=30)
                self.assertFalse(at_min.exception)
                self.assertEqual(len(at_min.error), 0)
                self.assertTrue(at_min.sidebar.checkbox[0].disabled)

            # 3. Mixed/string/missing rate_outlier and segment values normalize cleanly.
            mixed_path = Path(tmp) / "transects_mixed.geojson"
            mixed_gdf = gpd.GeoDataFrame(
                {
                    "transect_id": [0, 1, 2, 3, 4],
                    "lrr": [-150.0, -4.0, -8.0, 2.0, 6.0],
                    "rate_outlier": [True, "false", "1.0", None, "0.0"],
                    "segment": [" gautami_outer ", None, "coringa_kakinada_bay", float("nan"), "gautami_outer"],
                },
                geometry=[
                    LineString([(637000, 1858000 + 200 * i), (637500, 1858000 + 200 * i)])
                    for i in range(5)
                ],
                crs="EPSG:32644",
            )
            mixed_gdf.to_file(mixed_path, driver="GeoJSON")
            tr_mix = dl.load_transects_geojson(mixed_path)
            self.assertEqual(tr_mix["rate_outlier"].tolist(), [True, False, True, False, False])
            self.assertEqual(tr_mix["rate_outlier"].dtype, bool)
            self.assertEqual(
                tr_mix["segment"].tolist(),
                ["gautami_outer", "", "coringa_kakinada_bay", "", "gautami_outer"],
            )
            self.assertFalse(dl._to_bool("not_a_bool"))
            self.assertFalse(dl._to_bool(float("inf")))

            rt_path = Path(tmp) / "transects_roundtrip.geojson"
            rt_path.write_bytes(dl.transects_to_geojson_bytes(tr_mix))
            tr_rt = dl.load_transects_geojson(rt_path)
            self.assertEqual(tr_rt["rate_outlier"].tolist(), tr_mix["rate_outlier"].tolist())
            self.assertEqual(tr_rt["segment"].tolist(), tr_mix["segment"].tolist())

            hs = dl.summarize_hotspots(tr_mix, top_n=5)
            self.assertIn("segment", hs["top_erosion"].columns)
            self.assertIn("rate_outlier", hs["top_erosion"].columns)

            seg_df = dl.summarize_segments(tr_mix).set_index("segment")
            self.assertEqual(sorted(seg_df.index.tolist()), ["coringa_kakinada_bay", "gautami_outer"])
            self.assertEqual(int(seg_df.loc["gautami_outer", "n_valid"]), 2)
            self.assertEqual(int(seg_df.loc["gautami_outer", "n_outliers"]), 1)
            self.assertAlmostEqual(float(seg_df.loc["gautami_outer", "mean_excl_outliers_m_yr"]), 6.0)
            self.assertTrue(np.isnan(float(seg_df.loc["coringa_kakinada_bay", "mean_excl_outliers_m_yr"])))

            # Map helper guards pd.NA / string booleans / malformed extras and escapes tooltips.
            raw_df = pd.DataFrame({
                "transect": [0, 1],
                "segment": ["gautami_outer", "<script>alert(1)</script>"],
                "rate_m_yr": [-150.0, -2.0],
                "rate_outlier": ["1.0", pd.NA],
                "epr": ["bad_epr", None],
                "lrr": [None, "bad_lrr"],
                "n_years": ["bad_years", 8],
                "lat0": [16.8, 16.81],
                "lon0": [82.3, 82.3],
                "lat1": [16.8, 16.81],
                "lon1": [82.31, 82.31],
            })
            html = mv.build_erosion_map(raw_df).get_root().render()
            self.assertIn("[gautami_outer]", html)
            self.assertIn("[OUTLIER]", html)
            self.assertNotIn("<script>alert(1)</script>", html)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html)

    def test_map_tooltip_neutralizes_template_literals_backticks_and_scripts(self):
        from dashboard import data_loader as dl
        from dashboard import map_view as mv

        # Shared coercion helpers drive both data_loader and map_view without divergence.
        self.assertIs(dl.to_bool, dl._to_bool)
        self.assertIs(dl.to_str, dl._to_str)
        for val, expected in (
            ("false", False),
            ("1.0", True),
            (pd.NA, False),
            (None, False),
            (float("inf"), False),
        ):
            self.assertEqual(mv._is_outlier(type("R", (), {"rate_outlier": val})()), expected)
            self.assertEqual(dl.to_bool(val), expected)
        for val, default, expected in (
            (None, "?", "?"),
            (pd.NA, "?", "?"),
            (float("nan"), "?", "?"),
            ("", "?", "?"),
            ("   ", "?", "?"),
            ("  gautami_outer  ", "", "gautami_outer"),
            (0, "?", "0"),
        ):
            self.assertEqual(dl.to_str(val, default=default), expected)

        payload_a = "`${7*7}`<script>alert(1)</script></script>"
        payload_b = "\\${7*7}`alert(2)`<script>alert(3)</script>"
        df = pd.DataFrame({
            "transect": [payload_a, payload_b, pd.NA, 0],
            "segment": [payload_b, payload_a, "${7*7}`<script>", "   "],
            "rate_m_yr": [-2.5, np.nan, 1.25, -1.0],
            "rate_outlier": ["false", "1.0", None, False],
            "lat0": [16.80, 16.81, 16.82, 16.83],
            "lon0": [82.30, 82.30, 82.30, 82.30],
            "lat1": [16.80, 16.81, 16.82, 16.83],
            "lon1": [82.31, 82.31, 82.31, 82.31],
        })

        for rendered, expected_count in (
            (mv.build_erosion_map(df).get_root().render(), 4),
            (mv.build_comparison_map(None, df, before=2018, after=2025).get_root().render(), 8),
        ):
            tooltips = re.findall(r"bindTooltip\(\s*`<div>(.*?)</div>`", rendered, flags=re.DOTALL)
            self.assertEqual(len(tooltips), expected_count)
            for body in tooltips:
                self.assertNotIn("<script", body.lower())
                self.assertNotIn("</script", body.lower())
                self.assertNotIn("${", body)
                self.assertNotIn("`", body)

            self.assertNotIn("${7*7}", rendered)
            self.assertNotIn("<script>alert(", rendered)
            self.assertIn("&#36;{7*7}", rendered)
            self.assertIn("&#96;", rendered)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;&lt;/script&gt;", rendered)
            self.assertTrue(any("no data [OUTLIER]" in body for body in tooltips))
            self.assertTrue(any("T? [" in body and "&#36;{7*7}" in body for body in tooltips))
            self.assertTrue(any("T0: -1.00 m/yr" in body for body in tooltips))

    def test_dashboard_segment_filter_and_robust_rate_ui(self):
        import streamlit as st

        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"CEMT_DATA_DIR": tmp}):
                gdf = gpd.GeoDataFrame(
                    {
                        "transect_id": [0, 1, 2, 3, 4],
                        "lrr": [-150.0, -10.0, -6.0, 12.0, 14.0],
                        "rate_outlier": [True, False, False, False, False],
                        "segment": [
                            "gautami_outer",
                            "gautami_outer",
                            "gautami_outer",
                            "hope_island_bay",
                            "hope_island_bay",
                        ],
                    },
                    geometry=[
                        LineString([(637000, 1858000 + 300 * i), (637500, 1858000 + 300 * i)])
                        for i in range(5)
                    ],
                    crs="EPSG:32644",
                )
                gdf.to_file(Path(tmp) / "transects.geojson", driver="GeoJSON")
                pd.DataFrame({"year": [2020, 2022], "area_ha": [40.0, 35.0], "mean_ndvi": [0.7, 0.6]}).to_csv(
                    Path(tmp) / "mangrove.csv", index=False
                )

                downloads: dict[str, bytes] = {}
                orig_dl = st.delta_generator.DeltaGenerator.download_button

                def _spy_download(self_dg, label, data, *args, **kwargs):
                    downloads[label] = data
                    return orig_dl(self_dg, label, data, *args, **kwargs)

                with patch.object(st.delta_generator.DeltaGenerator, "download_button", _spy_download):
                    at = AppTest.from_file(APP_PATH).run(timeout=30)
                    self.assertFalse(at.exception)
                    self.assertEqual(len(at.error), 0)
                    self.assertFalse(at.sidebar.checkbox[0].disabled)
                    metrics_map = {m.label: m for m in at.metric}
                    self.assertEqual(metrics_map["Median Rate"].value, "-6.00 m/yr")
                    self.assertEqual(metrics_map["Mean Rate"].value, "-28.00 m/yr")
                    self.assertIn("excl. 1 outliers: +2.50 m/yr", metrics_map["Mean Rate"].delta)
                    self.assertTrue(
                        any("Outliers flagged: **1**" in c.value and "Mean (excl. outliers): **+2.50 m/yr**" in c.value
                            for c in at.caption)
                    )
                    self.assertTrue(
                        any("segment" in df.value.columns and "gautami_outer" in df.value["segment"].tolist()
                            for df in at.dataframe)
                    )
                    self.assertEqual(len(downloads["Transects CSV"].decode("utf-8").splitlines()) - 1, 5)

                    # Combined Segment = gautami_outer + Hide rate outliers -> KPI stays full segment, view/exports hide outlier.
                    seg_box = next(sb for sb in at.sidebar.selectbox if sb.label == "Segment")
                    seg_box.select("gautami_outer").run(timeout=30)
                    at.sidebar.checkbox[0].check().run(timeout=30)
                    self.assertFalse(at.exception)
                    g_metrics = {m.label: m for m in at.metric}
                    self.assertEqual(g_metrics["Median Rate"].value, "-10.00 m/yr")
                    self.assertEqual(g_metrics["Mean Rate"].value, "-55.33 m/yr")
                    self.assertIn("excl. 1 outliers: -8.00 m/yr", g_metrics["Mean Rate"].delta)
                    self.assertTrue(any("Valid transects: **2** / 2 (hiding 1 outliers)" in c.value for c in at.caption))
                    self.assertEqual(len(downloads["Transects CSV"].decode("utf-8").splitlines()) - 1, 2)

                    # Uncheck hide outliers and filter to hope_island_bay -> robust/mean match +13.00 m/yr and 0 outliers.
                    at.sidebar.checkbox[0].uncheck().run(timeout=30)
                    seg_box = next(sb for sb in at.sidebar.selectbox if sb.label == "Segment")
                    seg_box.select("hope_island_bay").run(timeout=30)
                    self.assertFalse(at.exception)
                    scoped_metrics = {m.label: m for m in at.metric}
                    self.assertEqual(scoped_metrics["Median Rate"].value, "+13.00 m/yr")
                    self.assertEqual(scoped_metrics["Mean Rate"].value, "+13.00 m/yr")
                    self.assertEqual(scoped_metrics["Mean Rate"].delta, "0 flagged outliers")


if __name__ == "__main__":
    unittest.main()
