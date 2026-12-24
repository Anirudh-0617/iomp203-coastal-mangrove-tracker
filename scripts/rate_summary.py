"""Robust shoreline-rate summary per segment + outlier flag.

Writes report/tables/t3b_rate_robust.csv and adds boolean `rate_outlier`
(|rate| > 100 m/yr or robust z > 3.5 within segment) to data/transects.geojson.
Idempotent. Usage: .venv/bin/python scripts/rate_summary.py
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats

R = Path(__file__).resolve().parent.parent
DEFAULT_TRANSECTS = R / "data/transects.geojson"
DEFAULT_OUT_CSV = R / "report/tables/t3b_rate_robust.csv"


def _summary_row(name: str, s: pd.Series, flag: pd.Series) -> dict:
    s = s.dropna()
    return {
        "segment": name,
        "n": len(s),
        "n_outliers": int(flag.loc[s.index].sum()),
        "mean": s.mean(),
        "median": s.median(),
        "trimmed_mean_10pct": stats.trim_mean(s, 0.1),
        "mean_excl_outliers": s[~flag.loc[s.index]].mean(),
        "pct_eroding": 100 * (s < 0).mean(),
        "p5": s.quantile(0.05),
        "p95": s.quantile(0.95),
    }


def summarize_rates(
    gdf: gpd.GeoDataFrame | None = None,
    transects_path: Path = DEFAULT_TRANSECTS,
    out_csv: Path = DEFAULT_OUT_CSV,
    *,
    write_outputs: bool = True,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Flag `rate_outlier` transects and build the robust per-segment rate summary table."""
    g = gpd.read_file(transects_path) if gdf is None else gdf.copy()
    v = g["rate_m_yr"]
    med = g.groupby("segment")["rate_m_yr"].transform("median")
    mad = g.groupby("segment")["rate_m_yr"].transform(lambda s: (s - s.median()).abs().median())
    z = 0.6745 * (v - med) / mad.replace(0, np.nan)
    g["rate_outlier"] = ((v.abs() > 100) | (z.abs() > 3.5)).fillna(False)

    # Keep `geometry` last so exported GeoJSON property order stays consistent.
    if "geometry" in g.columns:
        cols = [c for c in g.columns if c != "geometry"] + ["geometry"]
        g = g[cols]

    rows = [_summary_row(k, d["rate_m_yr"], g["rate_outlier"]) for k, d in g.groupby("segment")] + [
        _summary_row("ALL", v, g["rate_outlier"])
    ]
    out = pd.DataFrame(rows).round(2)

    if write_outputs:
        transects_path.parent.mkdir(parents=True, exist_ok=True)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        g.to_file(transects_path, driver="GeoJSON")
        out.to_csv(out_csv, index=False)

    return g, out


if __name__ == "__main__":
    _, _out = summarize_rates()
    print(_out.to_string(index=False))
