"""Visual GMW v4.1.12 (2025) sample audit pairing high-res Esri Wayback WMTS imagery
and 2025 Sentinel-2 RGB across four 256x256 (2.56 km x 2.56 km) Coringa diagnostic windows.

Outputs:
  - report/figures/f12_gmw_visual_audit.png
  - report/tables/gmw_visual_audit.csv
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling, reproject

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_reference_shorelines import fetch_wayback_rgb_utm44n
from src import mangrove

DATA_DIR = ROOT / "data"
S2_2025_PATH = DATA_DIR / "coringa_sources" / "imagery" / "s2_l2a_44QPD_2025_20250213.tif"
GMW_2025_PATH = DATA_DIR / "coringa_sources" / "labels" / "gmw_v4112_2025_godavari.tif"
WATER_2025_PATH = DATA_DIR / "water_masks" / "water_2025.tif"
STRIP_PATH = DATA_DIR / "water_masks" / "coastal_strip.tif"

FIG_DIR = ROOT / "report" / "figures"
TABLE_DIR = ROOT / "report" / "tables"

AUDIT_WINDOWS = [
    {
        "window_id": "W1_coastal_fringe",
        "regime": "Coastal fringe (Coringa Bay / Seaward)",
        "cx": 643800.0,
        "cy": 1861500.0,
        "wayback_rel": "52304",
        "wayback_label": "Wayback rel=52304 (2025-09-04)",
    },
    {
        "window_id": "W2_interior_creek",
        "regime": "Interior tidal creek (Coringa WLS)",
        "cx": 640500.0,
        "cy": 1860000.0,
        "wayback_rel": "52304",
        "wayback_label": "Wayback rel=52304 (2025-09-04)",
    },
    {
        "window_id": "W3_inland_strip_aquaculture",
        "regime": "Inland 6 km strip / aquaculture edge",
        "cx": 635500.0,
        "cy": 1858500.0,
        "wayback_rel": "52304",
        "wayback_label": "Wayback rel=52304 (2025-09-04)",
    },
    {
        "window_id": "W4_pond_water_overlap",
        "regime": "Gautami pond / creek water overlap",
        "cx": 633500.0,
        "cy": 1834000.0,
        "wayback_rel": "52304",
        "wayback_label": "Wayback rel=52304 (2025-09-04)",
    },
]

# Populated strictly after inspecting report/figures/f12_gmw_visual_audit.png (and high-res row crops) via read_file.
VISUAL_OBSERVATIONS: dict[str, dict[str, str]] = {
    "W1_coastal_fringe": {
        "commission": (
            "GMW labels narrow (10-25 m) interior tidal creeks inside the W/SW mangrove canopy as mangrove "
            "(10.05 ha / 2.77% Otsu overlap, incl. SW diagonal channel & NW creek) and steps 1-2 GMW pixels (~25 m) "
            "onto bare surf/sandbar fringe on the E seaward shore."
        ),
        "omission": (
            "Minimal: closed canopy is captured; only minor 25 m block quantization along scalloped S/SE sandy beach gaps."
        ),
    },
    "W2_interior_creek": {
        "commission": (
            "GMW excludes only the wider N-S creek head and leaves the narrower E-SE creek arm (~20-40 m wide, "
            "open water in Wayback rel=52304 & S2 RGB) plus fine side creeks labeled as continuous mangrove "
            "(6.81 ha / 1.05% Otsu overlap)."
        ),
        "omission": (
            "Virtually none inside dense intact Coringa WLS canopy (649.99 of 655.36 ha total window); "
            "slight 25 m staircase edge along N creek bends."
        ),
    },
    "W3_inland_strip_aquaculture": {
        "commission": (
            "GMW includes narrow disturbed scrub/pond embankments along the SW mangrove-aquaculture transition "
            "and unmasked narrow upper-center creeks (0.28 ha / 0.05% overlap); main SW rectangular ponds are excluded."
        ),
        "omission": (
            "Minimal in GMW itself (only isolated narrow bund vegetation in SW ponds); critically, 78.33% of GMW "
            "mangrove here lies inland outside the dashed 6 km OSM strip (21.67% inside), which may cause baseline FN misses."
        ),
    },
    "W4_pond_water_overlap": {
        "commission": (
            "Water detected inside a GMW polygon, cause unconfirmed (cloud/shadow or real clearing), in an E-central creek loop "
            "(solid red overlap west of a small S2 cloud spot in Wayback rel=52304) plus unmasked ~20-30 m meandering "
            "NW/W tributary creeks & bank fringes (32.68 ha / 5.68% overlap)."
        ),
        "omission": (
            "Minimal: intact closed canopy is captured cleanly; minor 25 m pixel overhang along the SE cleared riverbank."
        ),
    },
}


def load_2025_layers() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, rasterio.Affine, rasterio.CRS]:
    with rasterio.open(S2_2025_PATH) as src:
        b4 = src.read(3).astype(np.float32) / 10000.0
        b3 = src.read(2).astype(np.float32) / 10000.0
        b2 = src.read(1).astype(np.float32) / 10000.0
        tr, crs = src.transform, src.crs
        shape = (src.height, src.width)
    rgb = np.stack([b4, b3, b2], axis=-1)
    rgb = np.clip(rgb / 0.22, 0.0, 1.0)
    rgb = np.power(np.where(np.isfinite(rgb), rgb, 0.0), 1.0 / 1.15)

    gmw = np.zeros(shape, dtype=np.uint8)
    with rasterio.open(GMW_2025_PATH) as gs:
        reproject(rasterio.band(gs, 1), gmw, dst_transform=tr, dst_crs=crs, resampling=Resampling.nearest)

    with rasterio.open(WATER_2025_PATH) as ws:
        water = ws.read(1)
    with rasterio.open(STRIP_PATH) as cs:
        strip = cs.read(1)

    return rgb, gmw, water, strip, tr, crs


def run_audit(half_px: int = 128, use_cache: bool = True) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(tempfile.gettempdir()) / "cemt_wayback_audit_cache"
    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)

    s2_rgb, gmw25, water25, strip, tr, crs = load_2025_layers()
    px_ha = mangrove._pixel_area_ha(tr, crs)

    fig, axes = plt.subplots(len(AUDIT_WINDOWS), 3, figsize=(13.5, 16.5))
    cmap_cls = mcolors.ListedColormap(["#E2E8F0", "#16A34A", "#0284C7", "#E11D48"])
    # 0=other/land, 1=GMW only, 2=Water only, 3=GMW & Water overlap

    rows = []
    for r_idx, spec in enumerate(AUDIT_WINDOWS):
        col0 = int((spec["cx"] - tr.c) / tr.a) - half_px
        row0 = int((tr.f - spec["cy"]) / (-tr.e)) - half_px
        col1, row1 = col0 + 2 * half_px, row0 + 2 * half_px

        xmin = tr.c + col0 * tr.a
        xmax = tr.c + col1 * tr.a
        ymax = tr.f + row0 * tr.e
        ymin = tr.f + row1 * tr.e
        extent = [xmin, xmax, ymin, ymax]

        s2_crop = s2_rgb[row0:row1, col0:col1]
        g_crop = gmw25[row0:row1, col0:col1] == 1
        w_crop = water25[row0:row1, col0:col1] == 1
        st_crop = strip[row0:row1, col0:col1] == 1
        ov_crop = g_crop & w_crop

        cache_file = cache_dir / f"{spec['window_id']}_rel{spec['wayback_rel']}_hp{half_px}_z17.npy"
        if use_cache and cache_file.exists():
            wb_rgb = np.load(cache_file)
        else:
            wb_rgb, _, _ = fetch_wayback_rgb_utm44n(
                spec["wayback_rel"],
                (xmin, ymin, xmax, ymax),
                res_m=2.0,
                zoom=17,
            )
            if use_cache:
                np.save(cache_file, wb_rgb)

        # Col 1: High-res Wayback + GMW contour + 6km strip contour
        ax_wb, ax_s2, ax_ov = axes[r_idx]
        ax_wb.imshow(wb_rgb, extent=extent, origin="upper")
        ax_wb.contour(g_crop.astype(float), levels=[0.5], colors=["#84CC16"], linewidths=1.3, extent=extent, origin="upper")
        if np.any(st_crop) and not np.all(st_crop):
            ax_wb.contour(st_crop.astype(float), levels=[0.5], colors=["#22D3EE"], linewidths=1.5, linestyles="--", extent=extent, origin="upper")
        ax_wb.set_title(f"{spec['window_id']}: {spec['wayback_label']}", fontsize=9)
        ax_wb.set_ylabel(spec["regime"], fontsize=9, fontweight="bold")
        ax_wb.set_xticks([])
        ax_wb.set_yticks([])

        # Col 2: 2025 S2 10m RGB + GMW contour
        ax_s2.imshow(s2_crop, extent=extent, origin="upper")
        ax_s2.contour(g_crop.astype(float), levels=[0.5], colors=["#84CC16"], linewidths=1.3, extent=extent, origin="upper")
        if np.any(st_crop) and not np.all(st_crop):
            ax_s2.contour(st_crop.astype(float), levels=[0.5], colors=["#22D3EE"], linewidths=1.5, linestyles="--", extent=extent, origin="upper")
        ax_s2.set_title("Sentinel-2 RGB (2025-02-13, 10 m) + GMW 2025", fontsize=9)
        ax_s2.set_xticks([])
        ax_s2.set_yticks([])

        # Col 3: Diagnostic overlap mask
        cls_arr = np.zeros_like(g_crop, dtype=np.uint8)
        cls_arr[g_crop & (~w_crop)] = 1
        cls_arr[(~g_crop) & w_crop] = 2
        cls_arr[ov_crop] = 3
        ax_ov.imshow(cls_arr, cmap=cmap_cls, vmin=0, vmax=3, extent=extent, origin="upper", interpolation="nearest")
        if np.any(st_crop) and not np.all(st_crop):
            ax_ov.contour(st_crop.astype(float), levels=[0.5], colors=["#0F172A"], linewidths=1.5, linestyles="--", extent=extent, origin="upper")
        gmw_ha = float(np.count_nonzero(g_crop) * px_ha)
        wat_ha = float(np.count_nonzero(w_crop) * px_ha)
        ov_ha = float(np.count_nonzero(ov_crop) * px_ha)
        ov_pct = float(100.0 * ov_ha / gmw_ha) if gmw_ha > 0 else 0.0
        strip_pct = float(100.0 * np.count_nonzero(g_crop & st_crop) / max(np.count_nonzero(g_crop), 1))
        ax_ov.set_title(f"GMW={gmw_ha:.1f} ha | Water={wat_ha:.1f} ha | Overlap={ov_ha:.2f} ha ({ov_pct:.1f}%)", fontsize=8.5)
        ax_ov.set_xticks([])
        ax_ov.set_yticks([])

        obs = VISUAL_OBSERVATIONS.get(spec["window_id"], {})
        rows.append(
            {
                "window_id": spec["window_id"],
                "regime": spec["regime"],
                "bounds_utm44n": f"[{int(xmin)}, {int(ymin)}, {int(xmax)}, {int(ymax)}]",
                "window_size_px_10m": f"{2*half_px}x{2*half_px}",
                "wayback_release": spec["wayback_rel"],
                "gmw_2025_ha": round(gmw_ha, 2),
                "water_2025_ha": round(wat_ha, 2),
                "gmw_water_overlap_ha": round(ov_ha, 2),
                "overlap_pct_of_gmw": round(ov_pct, 2),
                "gmw_inside_6km_strip_pct": round(strip_pct, 2),
                "audit_method": "agent/VLM visual inspection of Esri Wayback WMTS + S2 RGB",
                "commission_observed": obs.get("commission", "Pending visual inspection"),
                "omission_observed": obs.get("omission", "Pending visual inspection"),
            }
        )

    legend_handles = [
        Line2D([0], [0], color="#84CC16", lw=1.6, label="GMW v4.1.12 (2025) boundary"),
        Line2D([0], [0], color="#22D3EE", lw=1.6, ls="--", label="6 km OSM strip edge"),
        Patch(facecolor="#E2E8F0", edgecolor="#64748B", label="Non-mangrove / Land"),
        Patch(facecolor="#16A34A", label="GMW Mangrove only"),
        Patch(facecolor="#0284C7", label="Otsu Water only"),
        Patch(facecolor="#E11D48", label="GMW & Water overlap"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.968), ncol=3, fontsize=8.5, frameon=True)
    fig.suptitle("F12: Visual GMW v4.1.12 (2025) Label Audit — Esri Wayback WMTS vs. Sentinel-2 10 m", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.935])
    fig.savefig(FIG_DIR / "f12_gmw_visual_audit.png", dpi=220)
    plt.close(fig)

    pd.DataFrame(rows).to_csv(TABLE_DIR / "gmw_visual_audit.csv", index=False)
    print(f"[audit] Saved {FIG_DIR / 'f12_gmw_visual_audit.png'} & {TABLE_DIR / 'gmw_visual_audit.csv'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--half-px", type=int, default=128, help="Half-window size in 10m S2 pixels (128 -> 256x256)")
    p.add_argument("--no-cache", action="store_true", help="Re-fetch Wayback WMTS crops instead of reading temp cache")
    args = p.parse_args()
    run_audit(half_px=args.half_px, use_cache=not args.no_cache)


if __name__ == "__main__":
    main()
