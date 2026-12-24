"""Flag-only diagnosis of the rate_outlier transects (data/transects.geojson).

Rebuilds the exact transects and per-year shorelines used for the tracked rates
(same cleaning as run_coringa_baseline.run_shorelines_and_transects; reproduces
the stored rate_m_yr exactly), then assigns each flagged transect a heuristic
cause from its shoreline offsets and the yearly water masks along it.
Nothing in data/ is written.

Writes:
  report/tables/t3c_outlier_causes.csv   one row per flagged transect
  report/tables/t3c_cause_summary.csv    cause counts; rate stats with each cause removed
  report/figures/f_outlier_offsets.png
  report/figures/f_outlier_mask_profiles.png
  report/figures/f_outlier_causes_map.png
Usage: .venv/bin/python scripts/inspect_outliers.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))
sys.path.insert(0, str(R / "scripts"))
from src import shoreline  # noqa: E402
import run_coringa_baseline as rcb  # noqa: E402  (only helpers used; build_coastal_baseline NOT called: it rewrites data/)

YEARS = list(range(2018, 2026))
STEP = 5.0            # mask sampling step along transect (m)
OFF = 254             # sample falls outside the raster extent (not a mask gap)
GAP_FRAC = 0.10       # nodata share along transect that counts as a mask gap
NARROW_MAX = 100.0    # land run width (m) counted as narrow spit/island
NARROW_MIN = 30.0     # narrower land runs are treated as single-pixel mask speckle
INLAND_FRAC = 0.5     # water share in landward 200 m that marks an inlet/creek
RAPID_R2 = 0.9
RAPID_MIN_YEARS = 6
DRIVER_INFL = 0.25    # leave-one-year-out change in |rate| that marks a driving year
DEV_M = 50.0          # driving-year offset deviation from other years (m) = single-year jump
CAUSES = ["cloud/mask gap", "mask noise", "spit/narrow island",
          "tidal inlet/river mouth", "real rapid change", "unknown"]

def sample_profile(row, clean):
    """Per-year codes along the transect: 0 land, 1 water, 255 nodata (on grid, invalid), 254 off raster."""
    half = row.geometry.length / 2.0
    s = np.arange(-half, half + STEP / 2, STEP)
    xs = row.origin_x + s * row.nx
    ys = row.origin_y + s * row.ny
    out = {}
    for yr in YEARS:
        ocean, tf, _, valid = clean[yr]
        inv = ~tf
        cols, rws = inv * (xs, ys)
        rws = np.floor(rws).astype(int)
        cols = np.floor(cols).astype(int)
        H, W = valid.shape
        inside = (rws >= 0) & (rws < H) & (cols >= 0) & (cols < W)
        code = np.full(s.shape, OFF, dtype=np.uint8)          # off the raster extent
        code[inside] = 255                                      # on grid but invalid (nodata)
        ok = inside.copy()
        ok[inside] = valid[rws[inside], cols[inside]]
        code[ok] = np.where(np.asarray(ocean[rws[ok], cols[ok]]).astype(bool), 1, 0).astype(np.uint8)
        out[yr] = code
    return s, out, half


def narrow_land_runs(vals):
    """Land runs NARROW_MIN..NARROW_MAX m wide, flanked by water on both sides."""
    v = vals[vals != 255]
    if v.size < 3:
        return 0
    runs, cur, cnt = [], v[0], 1
    for x in v[1:]:
        if x == cur:
            cnt += 1
        else:
            runs.append((cur, cnt))
            cur, cnt = x, 1
    runs.append((cur, cnt))
    n = 0
    for i in range(1, len(runs) - 1):
        code, c = runs[i]
        width = c * STEP
        if code == 0 and runs[i - 1][0] == 1 and runs[i + 1][0] == 1 and NARROW_MIN <= width <= NARROW_MAX:
            n += 1
    return n


def fit(x, y):
    if len(x) < 2 or np.ptp(x) == 0:
        return np.nan, np.nan
    slope = np.polyfit(x, y, 1)[0]
    r = np.corrcoef(x, y)[0, 1]
    return slope, r * r


def main() -> None:
    """Rebuild shoreline intersections, diagnose flagged outliers, and write tables/figures."""
    baseline = gpd.read_file(R / "data/baseline_coringa.geojson").to_crs("EPSG:32644")
    clean = {}
    for yr in YEARS:
        w, valid, tr, crs = shoreline.load_water_mask(rcb.WATER_DIR / f"water_{yr}.tif", return_valid=True)
        clean[yr] = (rcb._clean_ocean_for_shoreline(w, valid), tr, crs, valid)
    shore = {yr: shoreline.extract_shoreline(clean[yr][0], clean[yr][1], valid_mask=clean[yr][3]) for yr in YEARS}

    frames, inter_frames, tid = [], [], 0
    for _, row in baseline.iterrows():
        tr_seg = shoreline.make_transects(
            row.geometry,
            spacing=rcb.TRANSECT_SPACING_M,
            half_length=float(row["half_length_m"]),
            crs="EPSG:32644",
        )
        tr_seg["transect_id"] = np.arange(tid, tid + len(tr_seg))
        inter = shoreline.transect_intersections(tr_seg, shore)
        res = shoreline.compute_rates(tr_seg, inter)
        res["segment"] = row["segment"]
        res["rate"] = res["lrr"]
        tid += len(res)
        frames.append(res)
        inter_frames.append(inter)
    trg = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), geometry="geometry", crs="EPSG:32644")
    inter_all = pd.concat(inter_frames, ignore_index=True)

    st = gpd.read_file(R / "data/transects.geojson")
    chk = st[["transect_id", "rate_m_yr"]].merge(trg[["transect_id", "rate"]], on="transect_id")
    diff = (chk.rate_m_yr - chk.rate).abs()
    print(f"reproduction: {int((diff < 0.01).sum())}/{len(chk)} identical to stored rate_m_yr "
          f"(remaining are NaN on both sides), max abs diff {np.nanmax(diff):.2e} m/yr")
    assert np.nanmax(diff) < 1e-6, "reproduction does not match stored rates"

    flag_ids = st.loc[st.rate_outlier.astype(bool), "transect_id"].tolist()
    seg_of = dict(zip(st.transect_id, st.segment))
    rate_of = dict(zip(st.transect_id, st.rate_m_yr))
    off_wide = inter_all.pivot(index="transect_id", columns="year", values="offset")

    # ---------- classify each flagged transect ----------
    records, profiles = [], {}
    for tid in flag_ids:
        row = trg.loc[trg.transect_id == tid].iloc[0]
        offs = off_wide.loc[tid] if tid in off_wide.index else pd.Series(dtype=float)
        yrs_used = [y for y in YEARS if pd.notna(offs.get(y, np.nan))]
        x = np.array(yrs_used, float)
        y = np.array([offs[v] for v in yrs_used], float)
        lrr_full, r2 = fit(x, y)

        best_y, best_infl, best_dev = None, 0.0, 0.0
        for k, yr in enumerate(yrs_used):
            keep = np.arange(len(x)) != k
            lrr_drop, _ = fit(x[keep], y[keep])
            if not np.isfinite(lrr_drop) or not np.isfinite(lrr_full):
                continue
            infl = abs(lrr_full - lrr_drop) / max(abs(lrr_full), 1e-9)
            if infl > best_infl:
                best_y, best_infl = yr, infl
                best_dev = abs(y[k] - np.median(y[keep]))

        s, prof, half = sample_profile(row, clean)
        profiles[tid] = (s, prof)
        on_grid = {yr: prof[yr] != OFF for yr in YEARS}
        nodata = {yr: float(np.mean(prof[yr][on_grid[yr]] == 255)) if on_grid[yr].any() else 1.0 for yr in YEARS}
        offgrid = float(np.mean([np.mean(prof[yr] == OFF) for yr in YEARS]))
        gap_years = [yr for yr in YEARS if nodata[yr] > GAP_FRAC]
        narrow = sum(narrow_land_runs(prof[yr]) for yr in yrs_used)
        inland = []
        for yr in yrs_used:
            land_side = (s <= -half + 200) & (prof[yr] != 255) & (prof[yr] != OFF)
            if land_side.any():
                inland.append(float(np.mean(prof[yr][land_side] == 1)) > INLAND_FRAC)
        inland_share = float(np.mean(inland)) if inland else 0.0

        if best_y is None or len(yrs_used) < 3:
            cause = "unknown"
        elif nodata[best_y] > GAP_FRAC:
            cause = "cloud/mask gap"
        elif best_infl >= DRIVER_INFL and best_dev >= DEV_M:
            cause = "mask noise"
        elif narrow >= 1:
            cause = "spit/narrow island"
        elif inland_share >= 0.5:
            cause = "tidal inlet/river mouth"
        elif np.isfinite(r2) and r2 >= RAPID_R2 and len(yrs_used) >= RAPID_MIN_YEARS:
            cause = "real rapid change"
        else:
            cause = "unknown"

        evidence = (f"n_years={len(yrs_used)}; r2={r2:.2f}; driver_year={best_y} "
                    f"infl={best_infl:.2f} dev={best_dev:.0f}m; nodata_gap_years={gap_years or 'none'}; "
                    f"narrow_land_runs={narrow}; inland_water_share_of_years={inland_share:.2f}; "
                    f"offgrid_share={offgrid:.2f}")
        records.append({"transect_id": tid, "segment": seg_of[tid], "rate": round(rate_of[tid], 2),
                        "cause": cause, "evidence": evidence})

    cdf = pd.DataFrame(records)
    cdf.to_csv(R / "report/tables/t3c_outlier_causes.csv", index=False)

    # ---------- cause counts and rate stats with each cause removed ----------
    cause_of = dict(zip(cdf.transect_id, cdf.cause))

    def _stats(keep_mask):
        v = st.loc[keep_mask & st.rate_m_yr.notna(), "rate_m_yr"]
        return len(v), v.mean(), v.median()

    everything = pd.Series(True, index=st.index)
    n0, m0, md0 = _stats(everything)
    summary = [{"group": "all transects (incl. flagged)", "n_removed": 0, "n": n0,
                "mean": round(m0, 2), "median": round(md0, 2), "d_mean": 0.0, "d_median": 0.0}]
    for c in CAUSES:
        ids = cdf.loc[cdf.cause == c, "transect_id"]
        n, m, md = _stats(~st.transect_id.isin(ids))
        summary.append({"group": f"remove cause: {c}", "n_removed": len(ids), "n": n,
                        "mean": round(m, 2), "median": round(md, 2),
                        "d_mean": round(m - m0, 2), "d_median": round(md - md0, 2)})
    n, m, md = _stats(~st.transect_id.isin(flag_ids))
    summary.append({"group": "remove all flagged", "n_removed": len(flag_ids), "n": n,
                    "mean": round(m, 2), "median": round(md, 2),
                    "d_mean": round(m - m0, 2), "d_median": round(md - md0, 2)})
    sumdf = pd.DataFrame(summary)
    counts = cdf.cause.value_counts().reindex(CAUSES, fill_value=0).rename_axis("cause").reset_index(name="n_flagged")
    sumdf.to_csv(R / "report/tables/t3c_cause_summary.csv", index=False)
    print(counts.to_string(index=False))
    print(sumdf.to_string(index=False))

    # ---------- figures ----------
    FIG = R / "report/figures"
    present = [c for c in CAUSES if (cdf.cause == c).any()]
    colors = {"cloud/mask gap": "#7b3294", "mask noise": "#e66101", "spit/narrow island": "#1b7837",
              "tidal inlet/river mouth": "#0571b0", "real rapid change": "#d7191c", "unknown": "#878787"}

    pick = []
    for c in present:
        pick += cdf.loc[cdf.cause == c, "transect_id"].head(3).tolist()
    ncol = 4
    nrow = int(np.ceil(len(pick) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 2.6 * nrow), squeeze=False)
    for ax, tid in zip(axes.flat, pick):
        o = off_wide.loc[tid].dropna()
        ax.plot(o.index, o.values, "o-", color=colors[cause_of[tid]])
        if len(o) >= 2:
            b = np.polyfit(o.index.values.astype(float), o.values, 1)
            xx = np.array([o.index.min(), o.index.max()])
            ax.plot(xx, np.polyval(b, xx), "k--", lw=0.8)
        ax.axhline(0, color="grey", lw=0.5)
        ax.set_title(f"T{tid} {seg_of[tid][:10]} {rate_of[tid]:.0f} m/yr\n{cause_of[tid]}", fontsize=8)
        ax.set_xticks(YEARS[::2])
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(pick):]:
        ax.axis("off")
    axes[0, 0].set_ylabel("offset (m, + seaward)", fontsize=8)
    fig.suptitle("Flagged transects: shoreline offset by year (dashed = linear fit)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "f_outlier_offsets.png", dpi=130)
    plt.close(fig)

    cmap = ListedColormap(["#d8b365", "#2166ac", "#bdbdbd"])  # land, water, nodata
    show = [cdf.loc[cdf.cause == c, "transect_id"].iloc[0] for c in present]
    fig, axes = plt.subplots(1, len(show), figsize=(3.2 * len(show), 4), squeeze=False)
    for ax, tid in zip(axes[0], show):
        s, prof = profiles[tid]
        M = np.vstack([np.where(prof[yr] == OFF, 2, np.where(prof[yr] == 255, 2, prof[yr])) for yr in YEARS])
        ax.imshow(M, aspect="auto", cmap=cmap, vmin=-0.5, vmax=2.5,
                  extent=[s[0], s[-1], YEARS[-1] + 0.5, YEARS[0] - 0.5], interpolation="nearest")
        for yr in YEARS:
            v = off_wide.loc[tid].get(yr, np.nan) if tid in off_wide.index else np.nan
            if pd.notna(v):
                ax.plot(v, yr, "k|", ms=8)
        ax.set_title(f"T{tid}\n{cause_of[tid]}", fontsize=8)
        ax.set_xlabel("distance from origin (m, + seaward)", fontsize=7)
        ax.tick_params(labelsize=7)
    axes[0, 0].set_ylabel("year", fontsize=8)
    fig.suptitle("Water mask along flagged transects (tan land, blue water, grey nodata, black tick = shoreline)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "f_outlier_mask_profiles.png", dpi=130)
    plt.close(fig)

    # midpoints in UTM (origin of each transect), reprojected for plotting
    mids = gpd.GeoSeries(gpd.points_from_xy(trg.origin_x, trg.origin_y), crs="EPSG:32644").to_crs("EPSG:4326")
    mid_xy = pd.DataFrame({"transect_id": trg.transect_id.values, "lon": mids.x.values, "lat": mids.y.values})
    fig, ax = plt.subplots(figsize=(6, 7))
    ax.scatter(mid_xy.lon, mid_xy.lat, s=2, color="#cccccc", label="not flagged")
    for c in present:
        sub = mid_xy[mid_xy.transect_id.isin(cdf.loc[cdf.cause == c, "transect_id"])]
        ax.scatter(sub.lon, sub.lat, s=18, color=colors[c], label=f"{c} (n={len(sub)})")
    ax.set_xlabel("lon")
    ax.set_ylabel("lat")
    ax.legend(fontsize=7, loc="best")
    ax.set_title("Flagged rate_outlier transects by inferred cause", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "f_outlier_causes_map.png", dpi=130)
    plt.close(fig)
    print("wrote t3c_outlier_causes.csv, t3c_cause_summary.csv, 3 figures")


if __name__ == "__main__":
    main()
