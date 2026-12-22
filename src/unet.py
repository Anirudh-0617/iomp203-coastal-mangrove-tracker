"""U-Net segmentation (256x256 Sentinel-2 patches) with held-out year split.

Input channels (7): B2, B3, B4, B8, B11, NDVI, NDWI.
Default classes (3): 0 = other, 1 = water, 2 = mangrove (255 = ignore).
Uses segmentation-models-pytorch (`smp.Unet`, `DiceLoss` / `FocalLoss`).
"""

import numpy as np
import rasterio
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader, Dataset

try:
    from src.gee_composites import EXPORT_BANDS
    from src.metrics import classification_metrics
except ImportError:
    from gee_composites import EXPORT_BANDS
    from metrics import classification_metrics

UNET_RAW_BANDS = ["B2", "B3", "B4", "B8", "B11"]
UNET_BANDS = UNET_RAW_BANDS + ["NDVI", "NDWI"]
CLASS_NAMES = {0: "other", 1: "water", 2: "mangrove"}
PATCH_SIZE = 256
IGNORE_INDEX = 255


def _norm_diff(a, b):
    denom = a + b
    out = np.full(a.shape, np.nan, dtype=np.float32)
    ok = np.isfinite(a) & np.isfinite(b) & (denom != 0)
    out[ok] = (a[ok] - b[ok]) / denom[ok]
    return out


def build_feature_stack(bands):
    """Stack UNET_BANDS into (7, H, W) float32 array and (H, W) boolean valid mask."""
    data = {k: np.asarray(v, dtype=np.float32) for k, v in bands.items()}
    if "NDVI" not in data and {"B8", "B4"}.issubset(data):
        data["NDVI"] = _norm_diff(data["B8"], data["B4"])
    if "NDWI" not in data and {"B3", "B8"}.issubset(data):
        data["NDWI"] = _norm_diff(data["B3"], data["B8"])
    missing = [b for b in UNET_BANDS if b not in data]
    if missing:
        raise ValueError(f"Missing required U-Net bands: {missing}")

    stack = np.stack([data[b] for b in UNET_BANDS], axis=0).astype(np.float32)
    valid = np.all(np.isfinite(stack), axis=0)
    if "valid" in data:
        valid &= np.asarray(bands["valid"], dtype=bool)
    stack = np.where(np.isfinite(stack), stack, 0.0)
    return stack, valid


def load_unet_raster(path):
    """Load a GeoTIFF containing UNET_BANDS (or UNET_RAW_BANDS) into ((7, H, W), valid_mask)."""
    with rasterio.open(path) as src:
        names = [d.strip() if d else "" for d in (src.descriptions or ())]
        if all(b in names for b in UNET_RAW_BANDS):
            band_map = {n: i for i, n in enumerate(names, start=1) if n in UNET_BANDS}
        elif any(names):
            missing = [b for b in UNET_RAW_BANDS if b not in names]
            raise ValueError(f"{path}: described bands {names} missing required {missing}")
        elif src.count == len(EXPORT_BANDS):
            band_map = {n: i for i, n in enumerate(EXPORT_BANDS, start=1) if n in UNET_BANDS}
        elif src.count == len(UNET_BANDS):
            band_map = {n: i for i, n in enumerate(UNET_BANDS, start=1)}
        elif src.count == len(UNET_RAW_BANDS):
            band_map = {n: i for i, n in enumerate(UNET_RAW_BANDS, start=1)}
        else:
            raise ValueError(f"{path}: expected {EXPORT_BANDS}, {UNET_BANDS}, or {UNET_RAW_BANDS}, got count={src.count}")

        bands = {}
        nodata = src.nodata
        for name, idx in band_map.items():
            arr = src.read(idx).astype(np.float32)
            if nodata is not None and not np.isnan(nodata):
                arr[arr == nodata] = np.nan
            bands[name] = arr
    return build_feature_stack(bands)


def build_label_mask(water_mask, mangrove_mask, valid=None, ignore_index=IGNORE_INDEX):
    """Combine binary masks into 0=other, 1=water, 2=mangrove (and ignore_index where invalid)."""
    water = np.asarray(water_mask, dtype=bool)
    mangrove = np.asarray(mangrove_mask, dtype=bool)
    if water.shape != mangrove.shape:
        raise ValueError(f"water_mask shape {water.shape} != mangrove_mask shape {mangrove.shape}")
    labels = np.zeros(water.shape, dtype=np.int64)
    labels[water] = 1
    labels[mangrove] = 2
    if valid is not None:
        labels[~np.asarray(valid, dtype=bool)] = ignore_index
    return labels


def _window_starts(length, patch_size, stride):
    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}")
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    if length < patch_size:
        raise ValueError(f"Raster dimension {length} < patch_size {patch_size}")
    starts = list(range(0, length - patch_size + 1, stride))
    if starts[-1] != length - patch_size:
        starts.append(length - patch_size)
    return starts


def extract_patches(image, mask, patch_size=PATCH_SIZE, stride=PATCH_SIZE,
                    ignore_index=IGNORE_INDEX, min_foreground_pixels=0):
    """Cut (C, H, W) image and (H, W) label mask into (patch_size x patch_size) patches."""
    img = np.asarray(image, dtype=np.float32)
    lbl = np.asarray(mask, dtype=np.int64)
    if img.ndim != 3 or lbl.ndim != 2 or img.shape[1:] != lbl.shape:
        raise ValueError(f"Expected image (C, H, W) and mask (H, W); got {img.shape}, {lbl.shape}")

    patches = []
    for r in _window_starts(lbl.shape[0], patch_size, stride):
        for c in _window_starts(lbl.shape[1], patch_size, stride):
            y_p = lbl[r:r + patch_size, c:c + patch_size]
            valid = y_p != ignore_index
            if not np.any(valid):
                continue
            if min_foreground_pixels > 0 and np.count_nonzero(valid & (y_p > 0)) < min_foreground_pixels:
                continue
            x_p = img[:, r:r + patch_size, c:c + patch_size]
            patches.append((x_p, y_p))
    return patches


def split_by_year(yearly_patches, holdout_year):
    """Hold out one year for validation; return (train_patches, val_patches)."""
    if holdout_year not in yearly_patches:
        raise ValueError(f"holdout_year {holdout_year} not in {sorted(yearly_patches)}")
    train_years = [y for y in sorted(yearly_patches) if y != holdout_year]
    if not train_years:
        raise ValueError("Need at least one non-holdout year for training")
    train_items = [p for y in train_years for p in yearly_patches[y]]
    val_items = list(yearly_patches[holdout_year])
    return train_items, val_items


class PatchDataset(Dataset):
    """PyTorch Dataset wrapping (C, H, W) float32 patches and (H, W) int64 label masks."""

    def __init__(self, patches, binary=False):
        self.patches = list(patches)
        self.binary = binary

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        x, y = self.patches[idx]
        x_t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        if self.binary:
            y_t = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)).unsqueeze(0)
        else:
            y_t = torch.from_numpy(np.ascontiguousarray(y, dtype=np.int64))
        return x_t, y_t


def default_device():
    """Return CUDA, MPS, or CPU torch.device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_unet(in_channels=len(UNET_BANDS), classes=3, encoder_name="resnet34",
               encoder_weights="imagenet", **kwargs):
    """Construct an smp.Unet for 7-band Sentinel-2 inputs."""
    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
        **kwargs,
    )


def build_loss(loss_name="dice", classes=3, ignore_index=IGNORE_INDEX):
    """Construct Dice or Focal loss from segmentation-models-pytorch."""
    mode = "binary" if classes == 1 else "multiclass"
    name = loss_name.lower()
    if name == "dice":
        return smp.losses.DiceLoss(mode=mode, from_logits=True, ignore_index=ignore_index)
    if name == "focal":
        return smp.losses.FocalLoss(mode=mode, ignore_index=ignore_index)
    raise ValueError(f"Unsupported loss_name {loss_name!r}; choose 'dice' or 'focal'")


def train_one_epoch(model, loader, optimizer, loss_fn, device=None):
    """Run one training epoch and return mean loss."""
    device = device or default_device()
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        bs = x.size(0)
        total += float(loss.detach()) * bs
        n += bs
    return total / n if n else float("nan")


@torch.no_grad()
def evaluate_loss(model, loader, loss_fn, device=None):
    """Evaluate mean loss without gradient tracking."""
    device = device or default_device()
    model.eval()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        loss = loss_fn(model(x), y)
        bs = x.size(0)
        total += float(loss.detach()) * bs
        n += bs
    return total / n if n else float("nan")


@torch.no_grad()
def evaluate_segmentation(model, loader, device=None, classes=3, ignore_index=IGNORE_INDEX,
                          class_names=CLASS_NAMES):
    """Evaluate IoU, per-class F1, and confusion matrix via src/metrics.py."""
    if classes < 1:
        raise ValueError(f"classes must be >= 1, got {classes}")
    device = device or default_device()
    model.eval()
    preds, trues = [], []
    for x, y in loader:
        logits = model(x.to(device))
        if classes == 1:
            pred = (torch.sigmoid(logits).squeeze(1) > 0.5).cpu().numpy().astype(np.int64)
            true = y.squeeze(1).cpu().numpy().astype(np.int64)
        else:
            pred = logits.argmax(dim=1).cpu().numpy()
            true = y.cpu().numpy()
        preds.append(pred)
        trues.append(true)
    if not trues:
        raise ValueError("Cannot evaluate segmentation on an empty loader")
    y_true = np.concatenate(trues, axis=0)
    y_pred = np.concatenate(preds, axis=0)
    valid = y_true != ignore_index
    labels = [0, 1] if classes == 1 else list(range(classes))
    names = {0: "background", 1: "foreground"} if (classes == 1 and class_names is CLASS_NAMES) else class_names
    return classification_metrics(
        y_true, y_pred, labels=labels, class_names=names, valid=valid
    )


def fit_unet(yearly_patches, holdout_year, epochs=10, batch_size=8, lr=1e-3,
             loss_name="dice", classes=3, encoder_name="resnet34",
             encoder_weights="imagenet", device=None):
    """Train smp.Unet holding out `holdout_year`; returns training history and model."""
    device = device or default_device()
    train_items, val_items = split_by_year(yearly_patches, holdout_year)
    binary = classes == 1
    train_loader = DataLoader(PatchDataset(train_items, binary=binary),
                              batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(PatchDataset(val_items, binary=binary),
                            batch_size=batch_size, shuffle=False)

    model = build_unet(
        in_channels=len(UNET_BANDS), classes=classes,
        encoder_name=encoder_name, encoder_weights=encoder_weights,
    ).to(device)
    loss_fn = build_loss(loss_name=loss_name, classes=classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    history = []
    for epoch in range(1, epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device=device)
        va_loss = evaluate_loss(model, val_loader, loss_fn, device=device)
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss})
    return model, history


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    torch.manual_seed(0)

    # Random-tensor smoke test only (no accuracy metrics computed or reported on random data).
    yearly_patches = {}
    for year in (2020, 2021, 2022):
        raw = {b: rng.uniform(0.01, 0.5, size=(300, 300)).astype(np.float32) for b in UNET_RAW_BANDS}
        stack, valid = build_feature_stack(raw)
        assert stack.shape == (7, 300, 300) and valid.all()
        mask = rng.integers(0, 3, size=(300, 300), dtype=np.int64)
        yearly_patches[year] = extract_patches(stack, mask, patch_size=PATCH_SIZE)
        assert len(yearly_patches[year]) == 4  # 2x2 snapped 256x256 windows over 300x300
        assert yearly_patches[year][0][0].shape == (7, 256, 256)
        assert yearly_patches[year][0][1].shape == (256, 256)

    train_items, val_items = split_by_year(yearly_patches, holdout_year=2022)
    assert len(train_items) == 8 and len(val_items) == 4

    dev = default_device()
    model, hist = fit_unet(
        yearly_patches, holdout_year=2022, epochs=1, batch_size=2,
        loss_name="dice", classes=3, encoder_weights=None, device=dev,
    )
    assert np.isfinite(hist[0]["train_loss"]) and np.isfinite(hist[0]["val_loss"])

    # Also verify FocalLoss forward/backward pass and output logits shape.
    focal = build_loss("focal", classes=3)
    x_rand = torch.randn(2, len(UNET_BANDS), PATCH_SIZE, PATCH_SIZE, device=dev)
    y_rand = torch.randint(0, 3, (2, PATCH_SIZE, PATCH_SIZE), device=dev)
    logits = model(x_rand)
    assert logits.shape == (2, 3, PATCH_SIZE, PATCH_SIZE)
    focal_val = float(focal(logits, y_rand).detach())
    assert np.isfinite(focal_val)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={dev}, bands={UNET_BANDS}, patch_shape={train_items[0][0].shape}")
    print(f"train_patches={len(train_items)} (years 2020-2021), val_patches={len(val_items)} (holdout 2022)")
    print(f"model_params={n_params}, logits_shape={tuple(logits.shape)}")
    print(f"smoke_loss: dice_train={hist[0]['train_loss']:.4f}, dice_val={hist[0]['val_loss']:.4f}, focal={focal_val:.4f}")
    print("SMOKE TEST PASSED")
