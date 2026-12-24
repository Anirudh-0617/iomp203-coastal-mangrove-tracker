"""Tidal normalisation of image-derived shoreline offsets (horizontal shift = vertical offset / tan beta).

Sign convention matches src/shoreline.py: offsets are positive seaward along the transect normal.
A waterline observed at tide height h_obs sits landward of the waterline at reference level h_ref
when h_obs > h_ref, so the correction moves it seaward:  correction = (h_obs - h_ref) / tan(beta).

Tide heights are INPUTS (same datum as h_ref). Nothing here fetches or invents tide data.
See docs/tide_data_guide.md.
"""
from __future__ import annotations

import numpy as np


def horizontal_shift(delta_h_m, tan_beta):
    """Seaward horizontal shift (m) for a vertical excess delta_h_m over a beach of slope tan_beta.

    delta_h_m may be a scalar or array; NaN propagates (no value is substituted).
    """
    tb = float(tan_beta)
    if not np.isfinite(tb) or tb <= 0:
        raise ValueError(f"tan_beta must be finite and > 0, got {tan_beta!r}")
    return np.asarray(delta_h_m, dtype=float) / tb


def correct_offset(offset_m, tide_m, ref_tide_m, tan_beta):
    """Tide-normalised shoreline offset (m, seaward positive) at reference level ref_tide_m.

    offset_m: raw offset from src/shoreline.transect_intersections (NaN allowed).
    tide_m: tide height at acquisition, same datum as ref_tide_m (NaN -> NaN result).
    """
    shift = horizontal_shift(np.asarray(tide_m, dtype=float) - float(ref_tide_m), tan_beta)
    return np.asarray(offset_m, dtype=float) + shift
