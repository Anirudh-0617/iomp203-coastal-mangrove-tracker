"""Robust shoreline-rate summary per segment + outlier flag.

Writes report/tables/t3b_rate_robust.csv and adds boolean `rate_outlier`
(|rate| > 100 m/yr or robust z > 3.5 within segment) to data/transects.geojson.
Idempotent. Usage: .venv/bin/python scripts/rate_summary.py
"""
import numpy as np, pandas as pd, geopandas as gpd
from scipy import stats
from pathlib import Path

R = Path(__file__).resolve().parent.parent
g = gpd.read_file(R / "data/transects.geojson")
v = g["rate_m_yr"]
med = g.groupby("segment")["rate_m_yr"].transform("median")
mad = g.groupby("segment")["rate_m_yr"].transform(lambda s: (s - s.median()).abs().median())
z = 0.6745 * (v - med) / mad.replace(0, np.nan)
g["rate_outlier"] = ((v.abs() > 100) | (z.abs() > 3.5)).fillna(False)
g.to_file(R / "data/transects.geojson", driver="GeoJSON")

def row(name, s, flag):
    s = s.dropna()
    return {"segment": name, "n": len(s), "n_outliers": int(flag.loc[s.index].sum()),
            "mean": s.mean(), "median": s.median(), "trimmed_mean_10pct": stats.trim_mean(s, 0.1),
            "mean_excl_outliers": s[~flag.loc[s.index]].mean(),
            "pct_eroding": 100 * (s < 0).mean(), "p5": s.quantile(.05), "p95": s.quantile(.95)}

rows = [row(k, d["rate_m_yr"], g["rate_outlier"]) for k, d in g.groupby("segment")] + [row("ALL", v, g["rate_outlier"])]
out = pd.DataFrame(rows).round(2)
out.to_csv(R / "report/tables/t3b_rate_robust.csv", index=False)
print(out.to_string(index=False))
