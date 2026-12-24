"""Check each baseline's transect normal (+offset) points seaward.

For every transect, compare mean water fraction (all yearly masks) in the outer
quarter on the +normal side vs the -normal side. Sea side should be wetter.
Usage: .venv/bin/python scripts/check_transect_orientation.py
"""
import numpy as np, geopandas as gpd, rasterio
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "data"
tr = gpd.read_file(D / "transects.geojson")
paths = sorted((D / "water_masks").glob("water_20*.tif"))
with rasterio.open(paths[0]) as r:
    crs = r.crs
tr = tr.to_crs(crs)
stack = []
for p in paths:
    with rasterio.open(p) as r:
        stack.append(r.read(1) == 1)
frac = np.mean(stack, axis=0)
with rasterio.open(paths[0]) as r:
    inv = ~r.transform
    H, W = frac.shape

def sample(x, y):
    c, rr = inv * (x, y)
    c, rr = int(c), int(rr)
    if 0 <= rr < H and 0 <= c < W:
        return frac[rr, c]
    return np.nan


def _nanmean_finite(vals):
    finite = [v for v in vals if np.isfinite(v)]
    return float(np.mean(finite)) if finite else np.nan


rows = []
for _, t in tr.iterrows():
    (x0, y0), (x1, y1) = list(t.geometry.coords)[0], list(t.geometry.coords)[-1]
    pos = _nanmean_finite([sample(x0 + (x1 - x0) * f, y0 + (y1 - y0) * f) for f in (0.75, 0.85, 0.95)])
    neg = _nanmean_finite([sample(x0 + (x1 - x0) * f, y0 + (y1 - y0) * f) for f in (0.25, 0.15, 0.05)])
    rows.append((t.segment, pos - neg))
import pandas as pd
df = pd.DataFrame(rows, columns=["segment", "d"]).dropna()
for seg, g in df.groupby("segment"):
    pct = 100 * (g.d > 0).mean()
    print(f"{seg}: n={len(g)} +side wetter in {pct:.0f}% of transects, mean diff {g.d.mean():+.2f}")
    print("  OK (+offset = seaward)" if pct >= 80 else ("  FLIPPED (+offset = landward)" if pct <= 20 else "  MIXED, inspect"))
