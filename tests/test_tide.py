"""Unit tests for src/tide.py tidal normalisation (sign convention and input validation)."""

import unittest

import numpy as np

from src import tide


class TideCorrectionTests(unittest.TestCase):
    def test_high_tide_moves_waterline_seaward(self):
        # 1.0 m above reference on a 1% beach -> 100 m seaward; raw offset -50 m (landward) -> +50 m
        self.assertAlmostEqual(float(tide.horizontal_shift(1.0, 0.01)), 100.0)
        self.assertAlmostEqual(float(tide.correct_offset(-50.0, 1.0, 0.0, 0.01)), 50.0)

    def test_reference_level_is_identity(self):
        self.assertAlmostEqual(float(tide.correct_offset(12.5, 0.4, 0.4, 0.02)), 12.5)

    def test_nan_tide_gives_nan_not_invented_value(self):
        out = tide.correct_offset(10.0, np.nan, 0.0, 0.01)
        self.assertTrue(np.isnan(out))

    def test_rejects_non_positive_slope(self):
        for bad in (0.0, -0.01, np.nan):
            with self.assertRaises(ValueError):
                tide.horizontal_shift(1.0, bad)

    def test_array_input(self):
        out = tide.correct_offset(np.array([0.0, np.nan]), np.array([0.5, 0.5]), 0.0, 0.005)
        np.testing.assert_allclose(out, [100.0, np.nan])


if __name__ == "__main__":
    unittest.main()
