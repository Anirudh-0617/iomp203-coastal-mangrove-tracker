"""Real-data U-Net training & Index-Baseline vs U-Net evaluation for Coringa (2018-2025).

Reuses `src/unet.py`, `src/mangrove.py`, `src/shoreline.py`, and `src/metrics.py`.
Modes:
  --prepare-only : Reproject GMW v4.1.12 labels onto the 5774x2704 EPSG:32644 S2 grid
                   and verify 7-channel Sentinel-2 stacks (works before water masks land).
  --train-eval   : (Default when no mode flag is given) Build 3-class labels with
                   `data/water_masks/water_{year}.tif`, train `smp.Unet` on 2018-2024
                   holding out 2025, evaluate both Index Baseline and U-Net on 2025 +
                   GMW v4.0 accuracy points + shorelines, and save checkpoint, CSV
                   tables, and F9/F10 figures.
  --eval-only    : Load `data/unet_coringa_best.pt` and run full evaluation & plotting.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.image import AxesImage
from matplotlib.patches import Patch
from rasterio.warp import Resampling, reproject
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import mangrove, metrics, shoreline, unet  # noqa: E402

IMAGERY_DIR = ROOT / "data" / "coringa_sources" / "imagery"
LABELS_DIR = ROOT / "data" / "coringa_sources" / "labels"
SHORE_DIR = ROOT / "data" / "coringa_sources" / "shorelines_and_tides"
WATER_DIR = ROOT / "data" / "water_masks"
GMW_UTM_DIR = ROOT / "data" / "gmw_masks"

CHECKPOINT_PATH = ROOT / "data" / "unet_coringa_best.pt"
VAL_METRICS_CSV = ROOT / "data" / "validation_metrics.csv"
T5_CSV = ROOT / "report" / "tables" / "t5_baseline_vs_unet.csv"
HISTORY_CSV = ROOT / "report" / "tables" / "unet_training_history.csv"
SUMMARY_JSON = ROOT / "report" / "tables" / "unet_eval_summary.json"
F9_PATH = ROOT / "report" / "figures" / "f9_unet_vs_label.png"
F10_PATH = ROOT / "report" / "figures" / "f10_confusion_matrix.png"

YEARS = list(range(2018, 2026))
HOLDOUT_YEAR = 2025
SCL_KEEP = (2, 4, 5, 6, 7)
PATCH_SIZE = unet.PATCH_SIZE  # 256


def set_seed(seed: int = 42) -> None:
    """Fix numpy and PyTorch random seeds for reproducible runs."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def find_s2_path(year: int) -> Path:
    """Locate the Sentinel-2 L2A GeoTIFF cutout for `year`."""
    matches = sorted(IMAGERY_DIR.glob(f"s2_l2a_44QPD_{year}_*.tif"))
    if not matches:
        raise FileNotFoundError(f"Missing Sentinel-2 cutout for {year} in {IMAGERY_DIR}")
    return matches[0]


def find_gmw_path(year: int) -> Path:
    """Locate the GMW v4.1.12 GeoTIFF label raster for `year`."""
    path = LABELS_DIR / f"gmw_v4112_{year}_godavari.tif"
    if not path.exists():
        raise FileNotFoundError(f"Missing GMW label raster: {path}")
    return path


def load_s2_unet_stack(s2_path: Path, return_mndwi: bool = False):
    """Load 6-band S2 cutout (B2,B3,B4,B8,B11,SCL) into 7-channel U-Net stack + valid mask.

    Masks raw DN == 0 and drops SCL outside {2,4,5,6,7}, scales B2..B11 by 1/10000.0,
    and delegates NDVI/NDWI computation to `src.unet.build_feature_stack`.
    """
    with rasterio.open(s2_path) as src:
        tr, crs, shape = src.transform, src.crs, src.shape
        names = [d.strip() if d else "" for d in (src.descriptions or ())]
        expected = ["B2", "B3", "B4", "B8", "B11", "SCL"]
        if names and list(names[:6]) != expected:
            raise ValueError(f"{s2_path}: unexpected band descriptions {names}")
        scl = src.read(6)
        valid = np.isin(scl, SCL_KEEP)
        raw_arrs = {}
        for idx, band in enumerate(unet.UNET_RAW_BANDS, start=1):
            arr = src.read(idx)
            valid &= arr > 0
            raw_arrs[band] = arr

    scaled = {}
    for band, arr in raw_arrs.items():
        scaled[band] = np.where(valid, arr.astype(np.float32) / 10000.0, np.nan)
    scaled["valid"] = valid

    stack, stack_valid = unet.build_feature_stack(scaled)
    if return_mndwi:
        mndwi = mangrove._norm_diff(scaled["B3"], scaled["B11"])
        return stack, stack_valid, tr, crs, shape, mndwi
    return stack, stack_valid, tr, crs, shape


def reproject_gmw_label(
    year: int,
    ref_shape: tuple[int, int],
    ref_transform: rasterio.Affine,
    ref_crs: rasterio.CRS,
    save_dir: Path | None = GMW_UTM_DIR,
) -> np.ndarray:
    """Reproject GMW v4.1.12 (arr==1 mangrove, nodata=0 background) onto S2 EPSG:32644 grid."""
    gmw_src_path = find_gmw_path(year)
    dst = np.zeros(ref_shape, dtype=np.uint8)
    with rasterio.open(gmw_src_path) as src:
        # GMW stores 1=mangrove, 0=non-mangrove with nodata=0.0; treat arr==1 explicitly.
        src_bin = (src.read(1) == 1).astype(np.uint8)
        reproject(
            source=src_bin,
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=ref_transform,
            dst_crs=ref_crs,
            resampling=Resampling.nearest,
            dst_nodata=None,
        )

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        out_path = save_dir / f"gmw_{year}.tif"
        with rasterio.open(
            out_path,
            "w",
            driver="GTiff",
            height=ref_shape[0],
            width=ref_shape[1],
            count=1,
            dtype="uint8",
            transform=ref_transform,
            crs=ref_crs,
            compress="DEFLATE",
        ) as out_dst:
            out_dst.write(dst, 1)
            out_dst.set_band_description(1, "gmw_mangrove")

    return dst == 1


def prepare_all_years(years: list[int] = YEARS) -> dict[int, dict]:
    """Verify S2 7-channel stacks and reproject GMW labels for all years onto the S2 grid."""
    info = {}
    ref_meta = None
    for yr in years:
        s2_path = find_s2_path(yr)
        stack, valid, tr, crs, shape = load_s2_unet_stack(s2_path)
        if ref_meta is None:
            ref_meta = (shape, tr, crs)
        else:
            assert (shape, tr, crs) == ref_meta, f"Grid mismatch for year {yr}"
        gmw_mask = reproject_gmw_label(yr, shape, tr, crs, save_dir=GMW_UTM_DIR)
        info[yr] = {
            "s2_path": str(s2_path),
            "valid_pct": float(100.0 * valid.mean()),
            "gmw_px": int(np.count_nonzero(gmw_mask)),
            "gmw_ha": float(np.count_nonzero(gmw_mask) * 0.01),
            "stack_shape": tuple(stack.shape),
        }
        print(
            f"[prepare] {yr}: stack={stack.shape}, valid={info[yr]['valid_pct']:.2f}%, "
            f"gmw_mangrove={info[yr]['gmw_px']} px ({info[yr]['gmw_ha']:.2f} ha)"
        )
    return info


def load_water_mask_aligned(
    year: int,
    ref_shape: tuple[int, int],
    ref_transform: rasterio.Affine,
    ref_crs: rasterio.CRS,
) -> tuple[np.ndarray, np.ndarray]:
    """Load `data/water_masks/water_{year}.tif` and verify exact alignment with S2 grid."""
    water_path = WATER_DIR / f"water_{year}.tif"
    if not water_path.exists():
        raise FileNotFoundError(
            f"Water mask not found: {water_path}. Waiting for @geo-runner water_masks outputs."
        )
    mask, valid, tr, crs = shoreline.load_water_mask(water_path, return_valid=True)
    if mask.shape != ref_shape or tr != ref_transform or crs != ref_crs:
        raise ValueError(
            f"Grid mismatch in {water_path}: got {(mask.shape, tr, crs)}, "
            f"expected {(ref_shape, ref_transform, ref_crs)}"
        )
    return np.asarray(mask, dtype=bool), np.asarray(valid, dtype=bool)


def _sample_year_patches(
    stack: np.ndarray,
    labels: np.ndarray,
    is_train: bool,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extract balanced 256x256 patches addressing mangrove class imbalance.

    - Uses `unet.extract_patches(..., min_foreground_pixels=256)` on stride=256 for
      coastal/water/mangrove patches.
    - For training years, oversamples mangrove-rich regions (stride=128 where mangrove >= 400 px)
      and includes a stratified sample of pure-inland (`other`) tiles so inland crops are not
      misclassified as mangroves during full-scene inference.
    """
    rng = np.random.default_rng(seed)

    # Validation patches: all stride=256 patches with any foreground (coastal/water/mangrove)
    # plus all stride=256 inland patches -> deterministic full-scene patch validation.
    if not is_train:
        return unet.extract_patches(
            stack,
            labels,
            patch_size=PATCH_SIZE,
            stride=PATCH_SIZE,
            ignore_index=unet.IGNORE_INDEX,
            min_foreground_pixels=256,
        )

    # 1) Base coastal/water/mangrove patches at stride=256
    fg_patches = unet.extract_patches(
        stack,
        labels,
        patch_size=PATCH_SIZE,
        stride=PATCH_SIZE,
        ignore_index=unet.IGNORE_INDEX,
        min_foreground_pixels=256,
    )
    # Split fg_patches into mangrove-bearing, coastal-boundary, and pure-open-water
    mangrove_256 = []
    coastal_256 = []
    pure_water = []
    for x_p, y_p in fg_patches:
        valid_p = y_p != unet.IGNORE_INDEX
        if np.count_nonzero(valid_p) < 0.5 * PATCH_SIZE * PATCH_SIZE:
            continue
        mng_cnt = int(np.count_nonzero(y_p == 2))
        other_cnt = int(np.count_nonzero(y_p == 0))
        if mng_cnt > 0:
            mangrove_256.append((x_p, y_p))
        elif other_cnt >= 256:
            coastal_256.append((x_p, y_p))
        else:
            pure_water.append((x_p, y_p))

    kept = list(mangrove_256)
    if coastal_256:
        idx = rng.choice(len(coastal_256), size=min(40, len(coastal_256)), replace=False)
        kept.extend(coastal_256[int(i)] for i in idx)
    if pure_water:
        idx = rng.choice(len(pure_water), size=min(8, len(pure_water)), replace=False)
        kept.extend(pure_water[int(i)] for i in idx)

    # 2) Pure-inland (`other`) hard-negative patches (NDVI crops/aquaculture outside water/mangrove)
    all_256 = unet.extract_patches(
        stack,
        labels,
        patch_size=PATCH_SIZE,
        stride=PATCH_SIZE,
        ignore_index=unet.IGNORE_INDEX,
        min_foreground_pixels=0,
    )
    inland = [
        (x_p, y_p)
        for x_p, y_p in all_256
        if np.count_nonzero((y_p != unet.IGNORE_INDEX) & (y_p > 0)) < 256
        and np.count_nonzero(y_p != unet.IGNORE_INDEX) >= 0.8 * PATCH_SIZE * PATCH_SIZE
    ]
    if inland:
        idx = rng.choice(len(inland), size=min(16, len(inland)), replace=False)
        kept.extend(inland[int(i)] for i in idx)

    # 3) Mangrove-dense overlapping patches (stride=128) for mangrove edge & class balance
    dense_candidates = unet.extract_patches(
        stack,
        labels,
        patch_size=PATCH_SIZE,
        stride=128,
        ignore_index=unet.IGNORE_INDEX,
        min_foreground_pixels=800,
    )
    mng_dense = [
        (x_p, y_p)
        for x_p, y_p in dense_candidates
        if np.count_nonzero(y_p == 2) >= 800
    ]
    if mng_dense:
        idx = rng.choice(len(mng_dense), size=min(40, len(mng_dense)), replace=False)
        kept.extend(mng_dense[int(i)] for i in idx)

    return kept


class AugmentPatchDataset(Dataset):
    """Dataset applying random D4 flip/90-deg rotation symmetries to 7-band S2 patches."""

    def __init__(self, patches: list[tuple[np.ndarray, np.ndarray]], augment: bool = False, seed: int = 42):
        self.patches = list(patches)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = self.patches[idx]
        if self.augment:
            k = int(self.rng.integers(0, 4))
            if k:
                x = np.rot90(x, k=k, axes=(1, 2))
                y = np.rot90(y, k=k, axes=(0, 1))
            if self.rng.random() < 0.5:
                x = np.flip(x, axis=2)
                y = np.flip(y, axis=1)
            if self.rng.random() < 0.5:
                x = np.flip(x, axis=1)
                y = np.flip(y, axis=0)
        x_t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        y_t = torch.from_numpy(np.ascontiguousarray(y, dtype=np.int64))
        return x_t, y_t


def build_unet_offline_safe(
    encoder_name: str = "resnet34",
    preferred_weights: str | None = "imagenet",
) -> tuple[torch.nn.Module, str | None]:
    """Instantiate `smp.Unet`, using cached imagenet weights if available else `None`."""
    if preferred_weights == "imagenet":
        try:
            model = unet.build_unet(
                in_channels=len(unet.UNET_BANDS),
                classes=3,
                encoder_name=encoder_name,
                encoder_weights="imagenet",
            )
            return model, "imagenet"
        except Exception as exc:
            print(f"[model] imagenet weights unavailable ({exc}); falling back to encoder_weights=None")

    model = unet.build_unet(
        in_channels=len(unet.UNET_BANDS),
        classes=3,
        encoder_name=encoder_name,
        encoder_weights=None,
    )
    return model, None


def build_yearly_patch_dataset(
    years: list[int] = YEARS,
    holdout_year: int = HOLDOUT_YEAR,
) -> dict[int, list[tuple[np.ndarray, np.ndarray]]]:
    """Build per-year patch lists using S2 stacks, GMW mangrove masks, and water_masks."""
    yearly_patches: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    for yr in years:
        t0 = time.time()
        stack, s2_valid, tr, crs, shape = load_s2_unet_stack(find_s2_path(yr))
        gmw_mask = reproject_gmw_label(yr, shape, tr, crs, save_dir=GMW_UTM_DIR)
        water_mask, water_valid = load_water_mask_aligned(yr, shape, tr, crs)
        valid = s2_valid & water_valid
        labels = unet.build_label_mask(water_mask, gmw_mask, valid=valid, ignore_index=unet.IGNORE_INDEX)
        is_train = yr != holdout_year
        patches = _sample_year_patches(stack, labels, is_train=is_train, seed=1000 + yr)
        yearly_patches[yr] = patches
        cnt0 = sum(int(np.count_nonzero(y == 0)) for _, y in patches)
        cnt1 = sum(int(np.count_nonzero(y == 1)) for _, y in patches)
        cnt2 = sum(int(np.count_nonzero(y == 2)) for _, y in patches)
        tot = max(cnt0 + cnt1 + cnt2, 1)
        print(
            f"[patches] {yr} ({'VAL' if not is_train else 'TRAIN'}): "
            f"{len(patches)} patches in {time.time() - t0:.1f}s | "
            f"other={100*cnt0/tot:.1f}%, water={100*cnt1/tot:.1f}%, mangrove={100*cnt2/tot:.1f}%"
        )
    return yearly_patches


@torch.no_grad()
def _evaluate_val_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_fn: torch.nn.Module,
    device: torch.device,
) -> tuple[float, dict]:
    """Compute validation loss and 3-class segmentation metrics in a single forward pass."""
    model.eval()
    total_loss, n = 0.0, 0
    preds, trues = [], []
    for x, y in loader:
        x_d, y_d = x.to(device), y.to(device)
        logits = model(x_d)
        loss = loss_fn(logits, y_d)
        bs = x.size(0)
        total_loss += float(loss.detach()) * bs
        n += bs
        preds.append(logits.argmax(dim=1).cpu().numpy())
        trues.append(y.numpy())
    y_true = np.concatenate(trues, axis=0)
    y_pred = np.concatenate(preds, axis=0)
    rep = metrics.classification_metrics(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        class_names=unet.CLASS_NAMES,
        valid=(y_true != unet.IGNORE_INDEX),
    )
    return (total_loss / n if n else float("nan")), rep


def train_coringa_unet(
    yearly_patches: dict[int, list[tuple[np.ndarray, np.ndarray]]],
    holdout_year: int = HOLDOUT_YEAR,
    epochs: int = 16,
    batch_size: int = 16,
    lr: float = 5e-4,
    loss_name: str = "dice",
    encoder_name: str = "resnet34",
    preferred_weights: str | None = "imagenet",
    checkpoint_path: Path = CHECKPOINT_PATH,
) -> tuple[torch.nn.Module, list[dict], str | None, torch.device]:
    """Train `smp.Unet` with DiceLoss on MPS/CPU and save best validation checkpoint."""
    device = unet.default_device()
    train_items, val_items = unet.split_by_year(yearly_patches, holdout_year)
    train_loader = DataLoader(
        AugmentPatchDataset(train_items, augment=True, seed=42),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        unet.PatchDataset(val_items, binary=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model, used_weights = build_unet_offline_safe(
        encoder_name=encoder_name,
        preferred_weights=preferred_weights,
    )
    model = model.to(device)
    loss_fn = unet.build_loss(loss_name=loss_name, classes=3, ignore_index=unet.IGNORE_INDEX)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    print(
        f"[train] device={device}, encoder={encoder_name}, encoder_weights={used_weights!r}, "
        f"loss={loss_name}, epochs={epochs}, batch_size={batch_size}, "
        f"train_patches={len(train_items)}, val_patches={len(val_items)}"
    )

    best_val_loss = float("inf")
    best_epoch = 0
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss = unet.train_one_epoch(model, train_loader, optimizer, loss_fn, device=device)
        va_loss, val_rep = _evaluate_val_epoch(model, val_loader, loss_fn, device=device)
        val_miou = float(val_rep["mean_iou"])
        val_mng_iou = float(val_rep["per_class"].set_index("class_id").loc[2, "iou"])
        cur_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        elapsed = time.time() - t0

        row = {
            "epoch": epoch,
            "train_loss": float(tr_loss),
            "val_loss": float(va_loss),
            "val_mean_iou": val_miou,
            "val_mangrove_iou": val_mng_iou,
            "lr": cur_lr,
            "elapsed_s": round(elapsed, 2),
        }
        history.append(row)
        marker = ""
        if va_loss < best_val_loss:
            best_val_loss = float(va_loss)
            best_epoch = epoch
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": best_epoch,
                    "val_loss": best_val_loss,
                    "train_loss": float(tr_loss),
                    "val_mean_iou": val_miou,
                    "val_mangrove_iou": val_mng_iou,
                    "encoder_name": encoder_name,
                    "encoder_weights": used_weights,
                    "in_channels": len(unet.UNET_BANDS),
                    "classes": 3,
                    "bands": unet.UNET_BANDS,
                    "class_names": unet.CLASS_NAMES,
                    "holdout_year": holdout_year,
                    "loss_name": loss_name,
                    "history": history,
                },
                checkpoint_path,
            )
            marker = " *best*"
        print(
            f"  Epoch {epoch:02d}/{epochs:02d} | train_loss={tr_loss:.4f} | val_loss={va_loss:.4f} | "
            f"val_mIoU={val_miou:.4f} | val_mng_IoU={val_mng_iou:.4f} | {elapsed:.1f}s{marker}"
        )

    HISTORY_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(HISTORY_CSV, index=False)

    # Reload best weights before returning
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"[train] Loaded best checkpoint from epoch {best_epoch} (val_loss={best_val_loss:.4f})")
    return model, history, used_weights, device


def _blend_weight_2d(patch_size: int) -> np.ndarray:
    """Smooth 2D raised-cosine window to eliminate tile-boundary seams during overlap inference."""
    w1d = np.hanning(patch_size + 2)[1:-1].astype(np.float32)
    w2d = np.outer(w1d, w1d)
    return np.maximum(w2d, 1e-3)


@torch.no_grad()
def predict_full_scene(
    model: torch.nn.Module,
    stack: np.ndarray,
    device: torch.device,
    patch_size: int = PATCH_SIZE,
    stride: int = 128,
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Run overlap-blended sliding-window inference over the full (7, H, W) scene.

    Returns (pred_classes (H, W) uint8, prob_map (3, H, W) float32).
    """
    model.eval()
    _, H, W = stack.shape
    rows = unet._window_starts(H, patch_size, stride)
    cols = unet._window_starts(W, patch_size, stride)
    coords = [(r, c) for r in rows for c in cols]

    prob_accum = np.zeros((3, H, W), dtype=np.float32)
    weight_accum = np.zeros((H, W), dtype=np.float32)
    w2d = _blend_weight_2d(patch_size)

    t0 = time.time()
    for start in range(0, len(coords), batch_size):
        batch_coords = coords[start : start + batch_size]
        batch_x = np.stack(
            [stack[:, r : r + patch_size, c : c + patch_size] for r, c in batch_coords],
            axis=0,
        )
        logits = model(torch.from_numpy(batch_x).to(device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        for idx, (r, c) in enumerate(batch_coords):
            prob_accum[:, r : r + patch_size, c : c + patch_size] += probs[idx] * w2d
            weight_accum[r : r + patch_size, c : c + patch_size] += w2d

    prob_map = prob_accum / np.maximum(weight_accum[None, :, :], 1e-6)
    pred = prob_map.argmax(axis=0).astype(np.uint8)
    print(f"[infer] Full-scene ({H}x{W}, {len(coords)} overlapping tiles) in {time.time() - t0:.1f}s")
    return pred, prob_map


def compute_index_baseline_2025(
    stack_2025: np.ndarray,
    mndwi_2025: np.ndarray,
    valid_2025: np.ndarray,
    water_2025: np.ndarray,
    transform: rasterio.Affine,
    crs: rasterio.CRS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the Index Baseline 3-class prediction on 2025 using `src/mangrove.py`.

    Matches `scripts/run_coringa_baseline.py` parity: uses pooled Otsu water mask
    (`water_2025.tif`, MNDWI > 0.081790), `ndvi_threshold=0.35`, and the 6000 m coastal
    strip around `osm_coringa_coastlines_utm44n.geojson` (`exclude_water=False`).
    """
    ndvi_2025 = stack_2025[5]
    strip_path = WATER_DIR / "coastal_strip.tif"
    if strip_path.exists():
        with rasterio.open(strip_path) as s_src:
            if s_src.shape == water_2025.shape and s_src.transform == transform and s_src.crs == crs:
                strip = s_src.read(1) > 0
            else:
                strip = None
    else:
        strip = None

    if strip is None:
        osm = gpd.read_file(SHORE_DIR / "osm_coringa_coastlines_utm44n.geojson")
        if osm.crs != crs:
            osm = osm.to_crs(crs)
        w18_path = WATER_DIR / "water_2018.tif"
        if w18_path.exists():
            ref_water, _ = load_water_mask_aligned(2018, water_2025.shape, transform, crs)
        else:
            ref_water = water_2025
        strip = mangrove.make_coastal_strip(
            ref_water, transform, crs=crs, width_m=6000.0, shoreline=osm, exclude_water=False
        )

    base_mng = mangrove.extract_mangrove_mask(
        ndvi_2025,
        mndwi_2025,
        strip,
        valid=valid_2025,
        water_mask=water_2025,
        ndvi_threshold=mangrove.DEFAULT_NDVI_THRESHOLD,
    )
    base_3cls = unet.build_label_mask(water_2025, base_mng, valid=valid_2025, ignore_index=unet.IGNORE_INDEX)
    return base_3cls, base_mng, strip


def _sample_acc_points(
    pred_mangrove: np.ndarray,
    valid_mask: np.ndarray,
    transform: rasterio.Affine,
    crs: rasterio.CRS,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Sample predicted mangrove mask at GMW v4.0 reference points inside the S2 grid."""
    pts = gpd.read_file(LABELS_DIR / "gmw_v40_acc_pts_godavari.geojson").to_crs(crs)
    H, W = pred_mangrove.shape
    xs = pts.geometry.x.to_numpy()
    ys = pts.geometry.y.to_numpy()
    rows, cols = rasterio.transform.rowcol(transform, xs, ys)
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    in_bounds = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)

    r_in = rows[in_bounds]
    c_in = cols[in_bounds]
    v_in = valid_mask[r_in, c_in]
    r_ok = r_in[v_in]
    c_ok = c_in[v_in]

    y_true = (pts.loc[in_bounds, "ref_col"].to_numpy()[v_in] == "Mangrove").astype(np.int64)
    y_pred = pred_mangrove[r_ok, c_ok].astype(np.int64)
    return y_true, y_pred, int(len(pts)), int(len(y_true))


def _clean_ocean_for_shoreline(water: np.ndarray, valid: np.ndarray, max_hole_px: int = 2000) -> np.ndarray:
    """Keep largest ocean-connected water body and fill small/east-edge glint holes."""
    from scipy.ndimage import label as nd_label

    lbl, _ = nd_label(np.asarray(water, dtype=bool) & np.asarray(valid, dtype=bool))
    cnt = np.bincount(lbl.ravel())
    cnt[0] = 0
    if cnt.max() == 0:
        return np.zeros_like(water, dtype=bool)
    ocean = lbl == int(np.argmax(cnt))

    hlbl, _ = nd_label(~ocean)
    hcnt = np.bincount(hlbl.ravel())
    hcnt[0] = 0
    east_edge_ids = set(np.unique(hlbl[:, -1]).tolist()) - {0}
    small_or_glint = (hcnt > 0) & (hcnt <= max_hole_px)
    for eid in east_edge_ids:
        small_or_glint[eid] = True
    return (ocean | small_or_glint[hlbl]) & valid


def _ocean_shoreline(
    water_mask: np.ndarray,
    valid_mask: np.ndarray,
    transform: rasterio.Affine,
    min_length: float = 1500.0,
):
    """Extract shoreline of cleaned ocean-connected water body (matches baseline)."""
    ocean = _clean_ocean_for_shoreline(water_mask, valid_mask)
    mls = shoreline.extract_shoreline(ocean, transform, min_length=min_length, valid_mask=valid_mask)
    return mls.simplify(5.0, preserve_topology=False)


def _aggregate_segment_transect_errors(
    pred_sh,
    ref_sh,
    base_gdf: gpd.GeoDataFrame,
    crs: rasterio.CRS,
    spacing: float = 100.0,
) -> dict:
    """Run segment-wise `metrics.transect_shoreline_error` and aggregate matched stats."""
    all_biases, all_maes, all_mses, all_maxs, all_n = [], [], [], [], []
    by_seg = {}
    for _, row in base_gdf.iterrows():
        seg = str(row.get("segment", row.get("segment_id", "seg")))
        seg_gdf = gpd.GeoDataFrame([row], geometry="geometry", crs=base_gdf.crs)
        half_len = float(row.get("half_length_m", 1200.0))
        try:
            te = metrics.transect_shoreline_error(
                pred_sh, ref_sh, seg_gdf, spacing=spacing, half_length=half_len, crs=crs
            )
            by_seg[seg] = te
            n = int(te["n_matched"])
            all_n.append(n)
            all_biases.append(float(te["bias_m"]) * n)
            all_maes.append(float(te["mae_m"]) * n)
            all_mses.append((float(te["rmse_m"]) ** 2) * n)
            all_maxs.append(float(te["max_m"]))
        except Exception as exc:
            by_seg[seg] = {"error": str(exc)}
    tot_n = sum(all_n)
    if tot_n == 0:
        return {"n_matched": 0, "by_segment": by_seg}
    return {
        "bias_m": float(sum(all_biases) / tot_n),
        "mae_m": float(sum(all_maes) / tot_n),
        "rmse_m": float(np.sqrt(sum(all_mses) / tot_n)),
        "max_m": float(max(all_maxs)),
        "n_matched": int(tot_n),
        "by_segment": by_seg,
    }


def _evaluate_shorelines_2025(
    water_otsu_2025: np.ndarray,
    water_unet_2025: np.ndarray,
    valid_2025: np.ndarray,
    transform: rasterio.Affine,
    crs: rasterio.CRS,
) -> dict[str, dict]:
    """Evaluate 2025 coastal shoreline accuracy in metres via `src/metrics.py`."""
    from shapely.ops import unary_union

    sh_otsu = _ocean_shoreline(water_otsu_2025, valid_2025, transform, min_length=1500.0)
    sh_unet = _ocean_shoreline(water_unet_2025, valid_2025, transform, min_length=1500.0)

    osm_gdf = gpd.read_file(SHORE_DIR / "osm_coringa_coastlines_utm44n.geojson")
    if osm_gdf.crs != crs:
        osm_gdf = osm_gdf.to_crs(crs)
    corridor = unary_union(osm_gdf.geometry).buffer(1000.0)
    sh_otsu_clip = sh_otsu.intersection(corridor)
    sh_unet_clip = sh_unet.intersection(corridor)

    res = {}
    # 1) Direct U-Net vs Otsu 2025 shoreline agreement inside the 1 km coastal corridor
    res["unet_vs_otsu_2025"] = metrics.shoreline_error(
        sh_unet_clip, sh_otsu_clip, sample_spacing=25.0, crs=crs
    )
    # 2) Both models vs independent OSM coastline geometry (1 km coastal corridor)
    res["baseline_vs_osm"] = metrics.shoreline_error(
        sh_otsu_clip, osm_gdf, sample_spacing=25.0, crs=crs
    )
    res["unet_vs_osm"] = metrics.shoreline_error(
        sh_unet_clip, osm_gdf, sample_spacing=25.0, crs=crs
    )

    # 3) Segment-wise transect shoreline error along data/baseline_coringa.geojson
    base_geojson = ROOT / "data" / "baseline_coringa.geojson"
    if base_geojson.exists():
        base_gdf = gpd.read_file(base_geojson)
        if base_gdf.crs != crs:
            base_gdf = base_gdf.to_crs(crs)
        res["unet_vs_otsu_transect"] = _aggregate_segment_transect_errors(
            sh_unet, sh_otsu, base_gdf, crs, spacing=100.0
        )
        res["baseline_vs_osm_transect"] = _aggregate_segment_transect_errors(
            sh_otsu, osm_gdf, base_gdf, crs, spacing=100.0
        )
        res["unet_vs_osm_transect"] = _aggregate_segment_transect_errors(
            sh_unet, osm_gdf, base_gdf, crs, spacing=100.0
        )

    return res


def _plot_f9(
    stack_2025: np.ndarray,
    y_true_2025: np.ndarray,
    base_pred_2025: np.ndarray,
    unet_pred_2025: np.ndarray,
    gmw_2025: np.ndarray,
    out_path: Path = F9_PATH,
) -> None:
    """Create Figure F9: held-out 2025 S2 RGB, Reference Label, Baseline, and U-Net crops."""
    # Pick 3 fixed informative 512x512 windows (5.12 km x 5.12 km):
    # Crop A: Core Coringa dense creek mangroves (row ~2200..2712, col ~1100..1612)
    # Crop B: Hope Island spit & Kakinada Bay interface (find top mangrove+water coastline window)
    # Crop C: Inland aquaculture / cropland border (west of core mangroves)
    H, W = y_true_2025.shape

    def _best_window(r_range, c_range, target_fn):
        best_score, best_rc = -1, (r_range[0], c_range[0])
        for r in range(r_range[0], min(r_range[1], H - 512 + 1), 128):
            for c in range(c_range[0], min(c_range[1], W - 512 + 1), 128):
                sc = target_fn(r, c)
                if sc > best_score:
                    best_score, best_rc = sc, (r, c)
        return best_rc

    crop_a = _best_window(
        (1800, 3200),
        (800, 2000),
        lambda r, c: min(
            int(np.count_nonzero(y_true_2025[r : r + 512, c : c + 512] == 2)),
            int(np.count_nonzero(y_true_2025[r : r + 512, c : c + 512] == 1)),
        ),
    )
    crop_b = _best_window(
        (200, 1400),
        (1500, 2400),
        lambda r, c: min(
            int(np.count_nonzero(y_true_2025[r : r + 512, c : c + 512] == 2)),
            int(np.count_nonzero(y_true_2025[r : r + 512, c : c + 512] == 1)),
            int(np.count_nonzero(y_true_2025[r : r + 512, c : c + 512] == 0)),
        ),
    )
    crop_c = _best_window(
        (1500, 4200),
        (0, 1300),
        lambda r, c: min(
            int(np.count_nonzero(y_true_2025[r : r + 512, c : c + 512] == 2)),
            int(np.count_nonzero(y_true_2025[r : r + 512, c : c + 512] == 0)),
        ),
    )

    crops = [
        ("Coringa Creek Core", crop_a),
        ("Hope Island / Kakinada Bay", crop_b),
        ("Inland Aquaculture Margin", crop_c),
    ]

    cmap = ListedColormap(["#d9d2b6", "#2b8cbe", "#1b7837", "#4d4d4d"])
    fig, axes = plt.subplots(3, 4, figsize=(15, 11.5), constrained_layout=True)
    col_titles = [
        "Sentinel-2 RGB (2025)",
        "Reference (GMW + Otsu Water)",
        "Index Baseline (NDVI >= 0.35)",
        "Trained U-Net (2025 Holdout)",
    ]

    for row_idx, (title, (r0, c0)) in enumerate(crops):
        r1, c1 = r0 + 512, c0 + 512
        rgb = np.stack(
            [stack_2025[2, r0:r1, c0:c1], stack_2025[1, r0:r1, c0:c1], stack_2025[0, r0:r1, c0:c1]],
            axis=-1,
        )
        rgb = np.clip(rgb / 0.25, 0.0, 1.0)

        lbl = np.where(y_true_2025[r0:r1, c0:c1] == 255, 3, y_true_2025[r0:r1, c0:c1])
        base = np.where(base_pred_2025[r0:r1, c0:c1] == 255, 3, base_pred_2025[r0:r1, c0:c1])
        unet_p = np.where(unet_pred_2025[r0:r1, c0:c1] == 255, 3, unet_pred_2025[r0:r1, c0:c1])

        valid_c = y_true_2025[r0:r1, c0:c1] != 255
        base_iou = metrics.iou_per_class(lbl, base, labels=[0, 1, 2], valid=valid_c)[2]
        unet_iou = metrics.iou_per_class(lbl, unet_p, labels=[0, 1, 2], valid=valid_c)[2]

        panels = [rgb, lbl, base, unet_p]
        sub_titles = [
            f"{title}\n(row {r0}:{r1}, col {c0}:{c1})",
            "GMW v4.1.12 + Otsu Water",
            f"Mangrove IoU = {base_iou:.3f}",
            f"Mangrove IoU = {unet_iou:.3f}",
        ]
        for col_idx, panel in enumerate(panels):
            ax = axes[row_idx, col_idx]
            if col_idx == 0:
                ax.imshow(panel)
            else:
                ax.imshow(panel, cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
            if row_idx == 0:
                ax.set_title(f"{col_titles[col_idx]}\n{sub_titles[col_idx]}", fontsize=10.5, fontweight="bold")
            else:
                ax.set_title(sub_titles[col_idx], fontsize=9.5)
            ax.set_xticks([])
            ax.set_yticks([])

    legend_handles = [
        Patch(facecolor="#d9d2b6", edgecolor="k", label="Other / Land (0)"),
        Patch(facecolor="#2b8cbe", edgecolor="k", label="Water (1)"),
        Patch(facecolor="#1b7837", edgecolor="k", label="Mangrove (2)"),
        Patch(facecolor="#4d4d4d", edgecolor="k", label="Ignore / Masked (255)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        fontsize=10,
        bbox_to_anchor=(0.5, -0.025),
    )
    fig.suptitle(
        "Figure F9: Held-Out 2025 Qualitative Comparison — Sentinel-2 RGB, Reference Label, Index Baseline & U-Net",
        fontsize=13,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_cm_axis(ax: plt.Axes, cm: np.ndarray, names: list[str], title: str) -> AxesImage:
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm / row_sums
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9.5)
    ax.set_yticklabels(names, fontsize=9.5)
    ax.set_xlabel("Predicted", fontsize=9.5)
    ax.set_ylabel("Reference", fontsize=9.5)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = 100.0 * cm_norm[i, j]
            cnt = cm[i, j]
            cnt_str = f"{cnt / 1e6:.2f}M" if cnt >= 1_000_000 else (f"{cnt / 1e3:.1f}k" if cnt >= 10_000 else f"{cnt:,}")
            txt_color = "white" if cm_norm[i, j] > 0.55 else "black"
            ax.text(j, i, f"{pct:.1f}%\n({cnt_str})", ha="center", va="center", color=txt_color, fontsize=8.8)
    return im


def _plot_f10(
    cm_base_3: np.ndarray,
    cm_unet_3: np.ndarray,
    cm_base_pts: np.ndarray,
    cm_unet_pts: np.ndarray,
    out_path: Path = F10_PATH,
) -> None:
    """Create Figure F10: Row-normalized confusion matrices for Baseline vs U-Net."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.5), constrained_layout=True)
    _plot_cm_axis(
        axes[0, 0],
        cm_base_3,
        ["Other (0)", "Water (1)", "Mangrove (2)"],
        "Index Baseline — 2025 Holdout (3-Class Pixels)",
    )
    _plot_cm_axis(
        axes[0, 1],
        cm_unet_3,
        ["Other (0)", "Water (1)", "Mangrove (2)"],
        "Trained U-Net — 2025 Holdout (3-Class Pixels)",
    )
    _plot_cm_axis(
        axes[1, 0],
        cm_base_pts,
        ["Other", "Mangrove"],
        "Index Baseline — GMW v4.0 Acc. Pts (n=958)",
    )
    im = _plot_cm_axis(
        axes[1, 1],
        cm_unet_pts,
        ["Other", "Mangrove"],
        "Trained U-Net — GMW v4.0 Acc. Pts (n=958)",
    )
    cbar = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02)
    cbar.set_label("Row-normalized recall fraction", fontsize=10)
    fig.suptitle(
        "Figure F10: Confusion Matrices — Index Baseline vs U-Net (Held-Out 2025 & GMW v4.0 Points)",
        fontsize=13,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def evaluate_and_export(
    model: torch.nn.Module,
    device: torch.device,
    encoder_weights_used: str | None,
    holdout_year: int = HOLDOUT_YEAR,
) -> dict:
    """Evaluate Index Baseline and U-Net on held-out 2025 + accuracy points + shorelines."""
    stack_25, s2_valid_25, tr, crs, shape, mndwi_25 = load_s2_unet_stack(
        find_s2_path(holdout_year), return_mndwi=True
    )
    gmw_25 = reproject_gmw_label(holdout_year, shape, tr, crs, save_dir=GMW_UTM_DIR)
    water_25, water_valid_25 = load_water_mask_aligned(holdout_year, shape, tr, crs)
    valid_25 = s2_valid_25 & water_valid_25

    y_true_3 = unet.build_label_mask(water_25, gmw_25, valid=valid_25, ignore_index=unet.IGNORE_INDEX)
    base_3, base_mng, _ = compute_index_baseline_2025(
        stack_25, mndwi_25, valid_25, water_25, tr, crs
    )
    unet_3, _ = predict_full_scene(model, stack_25, device=device, patch_size=PATCH_SIZE, stride=128)
    unet_mng = (unet_3 == 2) & valid_25
    unet_water = (unet_3 == 1) & valid_25

    # 1) Full-scene 3-class segmentation (0=other, 1=water, 2=mangrove)
    rep_base_3 = metrics.classification_metrics(
        y_true_3, base_3, labels=[0, 1, 2], class_names=unet.CLASS_NAMES, valid=valid_25
    )
    rep_unet_3 = metrics.classification_metrics(
        y_true_3, unet_3, labels=[0, 1, 2], class_names=unet.CLASS_NAMES, valid=valid_25
    )

    # 2) Binary Mangrove vs Non-Mangrove against independent GMW 2025
    rep_base_mng = metrics.classification_metrics(
        gmw_25, base_mng, labels=[False, True], class_names={False: "non_mangrove", True: "mangrove"}, valid=valid_25
    )
    rep_unet_mng = metrics.classification_metrics(
        gmw_25, unet_mng, labels=[False, True], class_names={False: "non_mangrove", True: "mangrove"}, valid=valid_25
    )

    # 3) GMW v4.0 Accuracy Points (1,000 points -> 958 in S2 bounds)
    y_pts, base_pts_pred, n_total_pts, n_in_pts = _sample_acc_points(base_mng, valid_25, tr, crs)
    _, unet_pts_pred, _, _ = _sample_acc_points(unet_mng, valid_25, tr, crs)
    rep_base_pts = metrics.classification_metrics(
        y_pts, base_pts_pred, labels=[0, 1], class_names={0: "other", 1: "mangrove"}
    )
    rep_unet_pts = metrics.classification_metrics(
        y_pts, unet_pts_pred, labels=[0, 1], class_names={0: "other", 1: "mangrove"}
    )

    # 4) Shoreline error in metres on 2025
    shore_res = _evaluate_shorelines_2025(water_25, unet_water, valid_25, tr, crs)

    # Build combined validation_metrics.csv (matches README.md & dashboard/data_loader.py schemas)
    val_rows = []
    for model_name, rep3 in (("Index Baseline", rep_base_3), ("U-Net", rep_unet_3)):
        sh_key = "baseline_vs_osm" if model_name == "Index Baseline" else "unet_vs_osm"
        sh_m = shore_res[sh_key]
        for row in rep3["per_class"].itertuples(index=False):
            val_rows.append({
                "dataset": "Holdout_2025_3Class",
                "model": model_name,
                "class_id": int(row.class_id),
                "class_name": str(row.class_name),
                "support": int(row.support),
                "tp": int(row.tp),
                "fp": int(row.fp),
                "fn": int(row.fn),
                "precision": round(float(row.precision), 6),
                "recall": round(float(row.recall), 6),
                "f1": round(float(row.f1), 6),
                "iou": round(float(row.iou), 6),
                "mean_iou": round(float(rep3["mean_iou"]), 6),
                "macro_f1": round(float(rep3["macro_f1"]), 6),
                "overall_accuracy": round(float(rep3["overall_accuracy"]), 6),
                "mae_m": round(float(sh_m["mae_m"]), 3),
                "rmse_m": round(float(sh_m["rmse_m"]), 3),
                "median_m": round(float(sh_m["median_m"]), 3),
                "p95_m": round(float(sh_m["p95_m"]), 3),
                "max_m": round(float(sh_m["max_m"]), 3),
                "hausdorff_m": round(float(sh_m["hausdorff_m"]), 3),
            })

    for model_name, rep_pts in (("Index Baseline", rep_base_pts), ("U-Net", rep_unet_pts)):
        for row in rep_pts["per_class"].itertuples(index=False):
            val_rows.append({
                "dataset": f"GMW_v40_AccPts_{n_in_pts}of{n_total_pts}",
                "model": model_name,
                "class_id": int(row.class_id),
                "class_name": str(row.class_name),
                "support": int(row.support),
                "tp": int(row.tp),
                "fp": int(row.fp),
                "fn": int(row.fn),
                "precision": round(float(row.precision), 6),
                "recall": round(float(row.recall), 6),
                "f1": round(float(row.f1), 6),
                "iou": round(float(row.iou), 6),
                "mean_iou": round(float(rep_pts["mean_iou"]), 6),
                "macro_f1": round(float(rep_pts["macro_f1"]), 6),
                "overall_accuracy": round(float(rep_pts["overall_accuracy"]), 6),
                "mae_m": np.nan,
                "rmse_m": np.nan,
                "median_m": np.nan,
                "p95_m": np.nan,
                "max_m": np.nan,
                "hausdorff_m": np.nan,
            })

    # Add direct U-Net vs Otsu 2025 shoreline agreement row
    u_o = shore_res["unet_vs_otsu_2025"]
    val_rows.append({
        "dataset": "Holdout_2025_Shoreline_UNet_vs_Otsu",
        "model": "U-Net vs Otsu Water",
        "class_id": 1,
        "class_name": "shoreline",
        "support": int(u_o["n_pred_points"]),
        "tp": np.nan,
        "fp": np.nan,
        "fn": np.nan,
        "precision": np.nan,
        "recall": np.nan,
        "f1": np.nan,
        "iou": np.nan,
        "mean_iou": np.nan,
        "macro_f1": np.nan,
        "overall_accuracy": np.nan,
        "mae_m": round(float(u_o["mae_m"]), 3),
        "rmse_m": round(float(u_o["rmse_m"]), 3),
        "median_m": round(float(u_o["median_m"]), 3),
        "p95_m": round(float(u_o["p95_m"]), 3),
        "max_m": round(float(u_o["max_m"]), 3),
        "hausdorff_m": round(float(u_o["hausdorff_m"]), 3),
    })

    val_df = pd.DataFrame(val_rows)
    VAL_METRICS_CSV.parent.mkdir(parents=True, exist_ok=True)
    val_df.to_csv(VAL_METRICS_CSV, index=False)

    # Build crisp side-by-side Table T5 (report/tables/t5_baseline_vs_unet.csv)
    t5_rows = []
    for cid, cname in unet.CLASS_NAMES.items():
        b_r = rep_base_3["per_class"].set_index("class_id").loc[cid]
        u_r = rep_unet_3["per_class"].set_index("class_id").loc[cid]
        for mname in ("iou", "f1", "precision", "recall"):
            bv, uv = float(b_r[mname]), float(u_r[mname])
            t5_rows.append({
                "evaluation_set": "Holdout 2025 (Full Scene 3-Class)",
                "class_or_scope": cname,
                "metric": mname.upper() if mname != "precision" else "Precision",
                "baseline": round(bv, 4),
                "unet": round(uv, 4),
                "delta": round(uv - bv, 4),
                "support": int(b_r["support"]),
            })
    for label, key in (("Mean IoU", "mean_iou"), ("Macro F1", "macro_f1"), ("Overall Accuracy", "overall_accuracy")):
        bv, uv = float(rep_base_3[key]), float(rep_unet_3[key])
        t5_rows.append({
            "evaluation_set": "Holdout 2025 (Full Scene 3-Class)",
            "class_or_scope": "all_classes",
            "metric": label,
            "baseline": round(bv, 4),
            "unet": round(uv, 4),
            "delta": round(uv - bv, 4),
            "support": int(rep_base_3["confusion_array"].sum()),
        })

    # GMW v4.0 accuracy points summary
    b_pts_mng = rep_base_pts["per_class"].set_index("class_id").loc[1]
    u_pts_mng = rep_unet_pts["per_class"].set_index("class_id").loc[1]
    for mname, label in (("iou", "Mangrove IoU"), ("f1", "Mangrove F1"), ("precision", "Mangrove Precision"), ("recall", "Mangrove Recall")):
        bv, uv = float(b_pts_mng[mname]), float(u_pts_mng[mname])
        t5_rows.append({
            "evaluation_set": f"GMW v4.0 Acc. Pts (n={n_in_pts}/{n_total_pts} in S2 bounds)",
            "class_or_scope": "mangrove",
            "metric": label,
            "baseline": round(bv, 4),
            "unet": round(uv, 4),
            "delta": round(uv - bv, 4),
            "support": int(b_pts_mng["support"]),
        })
    for label, key in (("Mean IoU", "mean_iou"), ("Macro F1", "macro_f1"), ("Overall Accuracy", "overall_accuracy")):
        bv, uv = float(rep_base_pts[key]), float(rep_unet_pts[key])
        t5_rows.append({
            "evaluation_set": f"GMW v4.0 Acc. Pts (n={n_in_pts}/{n_total_pts} in S2 bounds)",
            "class_or_scope": "all_classes",
            "metric": label,
            "baseline": round(bv, 4),
            "unet": round(uv, 4),
            "delta": round(uv - bv, 4),
            "support": int(n_in_pts),
        })

    # Shoreline errors vs OSM coastline (1 km coastal corridor, m)
    n_base_corr = int(shore_res["baseline_vs_osm"]["n_pred_points"])
    n_unet_corr = int(shore_res["unet_vs_osm"]["n_pred_points"])
    n_ref_corr = int(shore_res["unet_vs_osm"]["n_ref_points"])
    for key, label in (
        ("mae_m", "Shoreline Corridor MAE vs OSM (m)"),
        ("rmse_m", "Shoreline Corridor RMSE vs OSM (m)"),
        ("median_m", "Shoreline Corridor Median vs OSM (m)"),
        ("p95_m", "Shoreline Corridor P95 vs OSM (m)"),
        ("hausdorff_m", "Shoreline Corridor Hausdorff vs OSM (m)"),
    ):
        bv = float(shore_res["baseline_vs_osm"][key])
        uv = float(shore_res["unet_vs_osm"][key])
        t5_rows.append({
            "evaluation_set": "Holdout 2025 Shoreline vs OSM (1 km corridor)",
            "class_or_scope": f"shoreline (pts: base={n_base_corr}, unet={n_unet_corr}; osm_ref={n_ref_corr})",
            "metric": label,
            "baseline": round(bv, 2),
            "unet": round(uv, 2),
            "delta": round(uv - bv, 2),
            "support": n_ref_corr,
        })

    if shore_res.get("baseline_vs_osm_transect", {}).get("n_matched", 0) > 0 and shore_res.get("unet_vs_osm_transect", {}).get("n_matched", 0) > 0:
        n_base_tr = int(shore_res["baseline_vs_osm_transect"]["n_matched"])
        n_unet_tr = int(shore_res["unet_vs_osm_transect"]["n_matched"])
        for key, label in (
            ("mae_m", "Transect MAE vs OSM (m)"),
            ("rmse_m", "Transect RMSE vs OSM (m)"),
            ("bias_m", "Transect Bias vs OSM (m)"),
        ):
            bv = float(shore_res["baseline_vs_osm_transect"][key])
            uv = float(shore_res["unet_vs_osm_transect"][key])
            t5_rows.append({
                "evaluation_set": "Holdout 2025 Transect Error vs OSM",
                "class_or_scope": f"shoreline_transects (matched: base={n_base_tr}, unet={n_unet_tr})",
                "metric": label,
                "baseline": round(bv, 2),
                "unet": round(uv, 2),
                "delta": round(uv - bv, 2),
                "support": n_unet_tr,
            })

    # Direct U-Net vs Otsu 2025 shoreline agreement
    t5_rows.append({
        "evaluation_set": "Holdout 2025 U-Net vs Otsu Shoreline",
        "class_or_scope": "shoreline",
        "metric": "Shoreline MAE U-Net vs Otsu (m)",
        "baseline": 0.0,
        "unet": round(float(shore_res["unet_vs_otsu_2025"]["mae_m"]), 2),
        "delta": round(float(shore_res["unet_vs_otsu_2025"]["mae_m"]), 2),
        "support": int(shore_res["unet_vs_otsu_2025"]["n_pred_points"]),
    })
    if shore_res.get("unet_vs_otsu_transect", {}).get("n_matched", 0) > 0:
        t5_rows.append({
            "evaluation_set": "Holdout 2025 U-Net vs Otsu Shoreline",
            "class_or_scope": "shoreline_transects",
            "metric": "Transect MAE U-Net vs Otsu (m)",
            "baseline": 0.0,
            "unet": round(float(shore_res["unet_vs_otsu_transect"]["mae_m"]), 2),
            "delta": round(float(shore_res["unet_vs_otsu_transect"]["mae_m"]), 2),
            "support": int(shore_res["unet_vs_otsu_transect"]["n_matched"]),
        })

    # Mangrove area comparison on 2025
    gmw_ha = mangrove.mangrove_area_ha(gmw_25 & valid_25, tr, crs)
    base_ha = mangrove.mangrove_area_ha(base_mng, tr, crs)
    unet_ha = mangrove.mangrove_area_ha(unet_mng, tr, crs)
    t5_rows.append({
        "evaluation_set": "Holdout 2025 Mangrove Extent",
        "class_or_scope": "mangrove_ha (GMW ref = {:.2f} ha)".format(gmw_ha),
        "metric": "Predicted Mangrove Area (ha)",
        "baseline": round(base_ha, 2),
        "unet": round(unet_ha, 2),
        "delta": round(unet_ha - base_ha, 2),
        "support": int(np.count_nonzero(gmw_25 & valid_25)),
    })

    t5_df = pd.DataFrame(t5_rows)
    T5_CSV.parent.mkdir(parents=True, exist_ok=True)
    t5_df.to_csv(T5_CSV, index=False)

    # Generate F9 and F10 figures
    _plot_f9(stack_25, y_true_3, base_3, unet_3, gmw_25, out_path=F9_PATH)
    _plot_f10(
        rep_base_3["confusion_array"],
        rep_unet_3["confusion_array"],
        rep_base_pts["confusion_array"],
        rep_unet_pts["confusion_array"],
        out_path=F10_PATH,
    )

    summary = {
        "holdout_year": holdout_year,
        "encoder_name": "resnet34",
        "encoder_weights": encoder_weights_used,
        "gmw_2025_ha": round(gmw_ha, 2),
        "baseline_2025_ha": round(base_ha, 2),
        "unet_2025_ha": round(unet_ha, 2),
        "holdout_3class_baseline": {
            "mean_iou": round(float(rep_base_3["mean_iou"]), 4),
            "macro_f1": round(float(rep_base_3["macro_f1"]), 4),
            "overall_accuracy": round(float(rep_base_3["overall_accuracy"]), 4),
            "per_class": rep_base_3["per_class"].to_dict(orient="records"),
            "confusion_matrix": rep_base_3["confusion_array"].tolist(),
        },
        "holdout_3class_unet": {
            "mean_iou": round(float(rep_unet_3["mean_iou"]), 4),
            "macro_f1": round(float(rep_unet_3["macro_f1"]), 4),
            "overall_accuracy": round(float(rep_unet_3["overall_accuracy"]), 4),
            "per_class": rep_unet_3["per_class"].to_dict(orient="records"),
            "confusion_matrix": rep_unet_3["confusion_array"].tolist(),
        },
        "binary_mangrove_2025_baseline": rep_base_mng["per_class"].to_dict(orient="records"),
        "binary_mangrove_2025_unet": rep_unet_mng["per_class"].to_dict(orient="records"),
        "acc_pts_in_bounds": n_in_pts,
        "acc_pts_total": n_total_pts,
        "acc_pts_baseline": {
            "mean_iou": round(float(rep_base_pts["mean_iou"]), 4),
            "macro_f1": round(float(rep_base_pts["macro_f1"]), 4),
            "overall_accuracy": round(float(rep_base_pts["overall_accuracy"]), 4),
            "per_class": rep_base_pts["per_class"].to_dict(orient="records"),
            "confusion_matrix": rep_base_pts["confusion_array"].tolist(),
        },
        "acc_pts_unet": {
            "mean_iou": round(float(rep_unet_pts["mean_iou"]), 4),
            "macro_f1": round(float(rep_unet_pts["macro_f1"]), 4),
            "overall_accuracy": round(float(rep_unet_pts["overall_accuracy"]), 4),
            "per_class": rep_unet_pts["per_class"].to_dict(orient="records"),
            "confusion_matrix": rep_unet_pts["confusion_array"].tolist(),
        },
        "shoreline_errors_2025": shore_res,
    }
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2))
    print("\n=== T5 Baseline vs U-Net Summary ===")
    print(t5_df.to_string(index=False))
    print(f"\n[done] Saved {VAL_METRICS_CSV}, {T5_CSV}, {F9_PATH}, {F10_PATH}, {SUMMARY_JSON}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--prepare-only", action="store_true", help="Only verify S2 stacks & reproject GMW masks")
    mode_group.add_argument("--train-eval", action="store_true", help="Train on 2018-2024 and evaluate on 2025 (default)")
    mode_group.add_argument("--eval-only", action="store_true", help="Load best checkpoint and evaluate")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--loss", choices=("dice", "focal"), default="dice")
    parser.add_argument("--encoder-weights", default="imagenet")
    args = parser.parse_args()

    set_seed(42)
    if args.prepare_only:
        prepare_all_years(YEARS)
        return

    if args.eval_only:
        device = unet.default_device()
        ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
        model = unet.build_unet(
            in_channels=ckpt["in_channels"],
            classes=ckpt["classes"],
            encoder_name=ckpt["encoder_name"],
            encoder_weights=None,
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        evaluate_and_export(model, device, ckpt.get("encoder_weights"), holdout_year=ckpt.get("holdout_year", HOLDOUT_YEAR))
        return

    yearly_patches = build_yearly_patch_dataset(YEARS, holdout_year=HOLDOUT_YEAR)
    pref_weights = None if str(args.encoder_weights).lower() == "none" else args.encoder_weights
    model, _, used_weights, device = train_coringa_unet(
        yearly_patches,
        holdout_year=HOLDOUT_YEAR,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        loss_name=args.loss,
        preferred_weights=pref_weights,
        checkpoint_path=CHECKPOINT_PATH,
    )
    evaluate_and_export(model, device, used_weights, holdout_year=HOLDOUT_YEAR)


if __name__ == "__main__":
    main()
