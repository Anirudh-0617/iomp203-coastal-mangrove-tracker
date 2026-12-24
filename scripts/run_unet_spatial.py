"""Spatial-holdout U-Net test: train on 2018-2024 outside a held-out row block, test on 2025 inside it.

Compares against persistence (GMW 2024 as the 2025 prediction) on the same block and valid mask,
and against the temporal-holdout checkpoint (which saw the block in other years).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import run_unet_coringa as R  # noqa: E402
from src import mangrove, unet  # noqa: E402

R0, R1, BUF = 3608, 5052, 256  # held-out rows; training labels in [R0-BUF, R1+BUF) are ignored
OUT = ROOT / "report/tables/unet_spatial_holdout.json"
CKPT = ROOT / "data/unet_coringa_spatial.pt"


def iou(t, p):
    tp = int((t & p).sum()); fp = int((~t & p).sum()); fn = int((t & ~p).sum())
    return {"iou": tp / max(tp + fp + fn, 1), "tp": tp, "fp": fp, "fn": fn}


def build_train(years):
    patches = []
    for yr in years:
        stack, s2v, tr, crs, shape = R.load_s2_unet_stack(R.find_s2_path(yr))
        gmw = R.reproject_gmw_label(yr, shape, tr, crs, save_dir=R.GMW_UTM_DIR)
        wm, wv = R.load_water_mask_aligned(yr, shape, tr, crs)
        lab = unet.build_label_mask(wm, gmw, valid=s2v & wv, ignore_index=unet.IGNORE_INDEX)
        lab[max(R0 - BUF, 0): R1 + BUF, :] = unet.IGNORE_INDEX
        p = R._sample_year_patches(stack, lab, is_train=True, seed=1000 + yr)
        patches += p
        print(f"[patches] {yr}: {len(p)}", flush=True)
    return patches


def train(patches, epochs, bs=16, lr=5e-4):
    R.set_seed(42)
    dev = unet.default_device()
    loader = DataLoader(R.AugmentPatchDataset(patches, augment=True, seed=42), batch_size=bs, shuffle=True, num_workers=0)
    model, w = R.build_unet_offline_safe(encoder_name="resnet34", preferred_weights="imagenet")
    model = model.to(dev)
    loss_fn = unet.build_loss(loss_name="dice", classes=3, ignore_index=unet.IGNORE_INDEX)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    for ep in range(1, epochs + 1):
        t0 = time.time()
        l = unet.train_one_epoch(model, loader, opt, loss_fn, device=dev)
        sch.step()
        print(f"  epoch {ep}/{epochs} loss={l:.4f} {time.time()-t0:.0f}s", flush=True)
    torch.save(
        {
            "epoch": epochs,
            "epochs": epochs,
            "encoder_weights": w,
            "model_state_dict": model.state_dict(),
            "rows": [R0, R1],
            "buf": BUF,
        },
        CKPT,
    )
    return model, dev, w


def predict_block(model, dev, stack):
    a, b = max(R0 - 128, 0), min(R1 + 128, stack.shape[1])
    pred, _ = R.predict_full_scene(model, stack[:, a:b, :], device=dev, patch_size=R.PATCH_SIZE, stride=128)
    return pred[R0 - a: R1 - a, :]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()
    R.set_seed(42)
    dev = unet.default_device()
    if a.eval_only:
        model, _ = R.build_unet_offline_safe(encoder_name="resnet34", preferred_weights=None)
        model.load_state_dict(torch.load(CKPT, map_location=dev, weights_only=False)["model_state_dict"])
        model = model.to(dev)
    else:
        model, dev, _ = train(build_train(range(2018, 2025)), a.epochs)

    stack, s2v, tr, crs, shape = R.load_s2_unet_stack(R.find_s2_path(2025))
    g25 = R.reproject_gmw_label(2025, shape, tr, crs, save_dir=R.GMW_UTM_DIR) > 0
    g24 = R.reproject_gmw_label(2024, shape, tr, crs, save_dir=R.GMW_UTM_DIR) > 0
    wm, wv = R.load_water_mask_aligned(2025, shape, tr, crs)
    px_ha = mangrove._pixel_area_ha(tr, crs)
    valid = (s2v & wv)[R0:R1, :]
    t = g25[R0:R1, :] & valid
    res = {"block_rows": [R0, R1], "train_buffer_px": BUF, "valid_px": int(valid.sum()),
           "gmw2025_mangrove_ha_in_block": float(t.sum() * px_ha)}
    res["persistence_gmw2024_valid_block"] = iou(t, g24[R0:R1, :] & valid)
    res["unet_spatial_holdout"] = iou(t, (predict_block(model, dev, stack) == 2) & valid)
    # temporal-holdout model (trained on this block in 2018-2024)
    m2, _ = R.build_unet_offline_safe(encoder_name="resnet34", preferred_weights=None)
    m2.load_state_dict(torch.load(R.CHECKPOINT_PATH, map_location=dev, weights_only=False)["model_state_dict"])
    res["unet_temporal_holdout_same_block"] = iou(t, (predict_block(m2.to(dev), dev, stack) == 2) & valid)
    # whole-grid persistence on valid mask only, for report correction
    vf = s2v & wv
    res["persistence_gmw2024_valid_fullscene"] = iou(g25 & vf, g24 & vf)
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
