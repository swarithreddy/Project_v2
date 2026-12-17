"""Milestone 4C-1: Pre-flight verified FP16 training of MobileNetV3-Large and ConvNeXt-Tiny on RTX 3050."""

from __future__ import annotations

import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from shared.preflight import run_preflight

DATA_DIR = Path("datasets/processed/vision")
CACHE_DIR = DATA_DIR / "cache_256"
MODELS_ROOT = Path("models/vision")
LOG_PATH = Path("evaluation/reports/m4_vision_train_log.json")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
MODELS_ROOT.mkdir(parents=True, exist_ok=True)

SEED = 42
IMG_SIZE = 224
EPOCHS = 8

CANDIDATES = [
    {"name": "mobilenetv3_large", "arch": "mobilenetv3_large_100", "batch_size": 32, "grad_accum": 1, "lr": 3e-4},
    {"name": "convnext_tiny", "arch": "convnext_tiny", "batch_size": 16, "grad_accum": 2, "lr": 1e-4},
]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cache_resized_images(dfs: list[pd.DataFrame]) -> dict[str, Path]:
    """Pre-resize 1920x1080 PNGs to 256x256 RGB JPEGs once so GPU epochs aren't CPU-decode bottlenecked."""
    all_rows = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["file_name"])
    mapping: dict[str, Path] = {}
    to_build: list[tuple[str, str, Path]] = []

    for fname, lp in zip(all_rows["file_name"], all_rows["local_path"]):
        h = hashlib.md5(str(fname).encode("utf-8")).hexdigest()
        out_p = CACHE_DIR / f"{h}.jpg"
        mapping[str(fname)] = out_p
        if not (out_p.exists() and out_p.stat().st_size > 0):
            to_build.append((str(fname), str(lp), out_p))

    if to_build:
        for _, lp, out_p in tqdm(to_build, desc="Caching 256x256 RGB"):
            with Image.open(lp) as im:
                im.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR).save(out_p, "JPEG", quality=92)
    else:
        print(f"Using existing 256x256 RGB cache ({len(mapping)} images in {CACHE_DIR})")
    return mapping


class ScreenshotDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cache_map: dict[str, Path], transform) -> None:
        self.paths = [cache_map[f] for f in df["file_name"].tolist()]
        self.labels = df["label"].to_numpy(np.float32)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as im:
            x = self.transform(im.convert("RGB"))
        return x, torch.tensor(self.labels[idx], dtype=torch.float32)


def get_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    # No horizontal flip: preserves readable UI text/logo layout on webpage screenshots
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.82, 1.0), ratio=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_tf, eval_tf


@torch.no_grad()
def eval_loader(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    probs_list, y_list = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=True):
            logits = model(x).squeeze(-1)
        probs_list.append(torch.sigmoid(logits.float()).cpu().numpy())
        y_list.append(y.numpy())
    probs = np.concatenate(probs_list)
    y_true = np.concatenate(y_list).astype(int)
    preds = (probs >= 0.5).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
    }


def train_one(
    cfg: dict[str, Any],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cache_map: dict[str, Path],
    device: torch.device,
) -> dict[str, Any]:
    set_seed(SEED)
    name, arch = cfg["name"], cfg["arch"]
    bs, accum, lr = cfg["batch_size"], cfg["grad_accum"], cfg["lr"]
    save_dir = MODELS_ROOT / name
    save_dir.mkdir(parents=True, exist_ok=True)

    train_tf, eval_tf = get_transforms()
    train_ds = ScreenshotDataset(train_df, cache_map, train_tf)
    val_ds = ScreenshotDataset(val_df, cache_map, eval_tf)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)

    print(f"\n=== Training {name} ({arch}) | bs={bs}x{accum} | lr={lr} | epochs={EPOCHS} ===")
    model = timm.create_model(arch, pretrained=True, num_classes=1).to(device)

    n_pos = max(int((train_df["label"] == 1).sum()), 1)
    n_neg = int((train_df["label"] == 0).sum())
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Pre-training 1-batch GPU forward+backward VRAM smoke test
    torch.cuda.reset_peak_memory_stats(device)
    sx, sy = next(iter(train_loader))
    sx, sy = sx.to(device), sy.to(device)
    with torch.amp.autocast("cuda", enabled=True):
        sloss = criterion(model(sx).squeeze(-1), sy)
    sloss.backward()
    model.zero_grad(set_to_none=True)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    print(f"  GPU smoke test passed | 1-batch peak VRAM: {peak_mb:.0f} MiB | pos_weight={n_neg / n_pos:.2f}")
    del sx, sy, sloss
    torch.cuda.empty_cache()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    opt_steps_per_ep = (len(train_loader) + accum - 1) // accum
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt_steps_per_ep * EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    best_pr_auc = -1.0
    best_metrics: dict[str, float] = {}
    history = []
    t_start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        ep_t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        for step, (x, y) in enumerate(tqdm(train_loader, desc=f"{name} Ep {epoch}/{EPOCHS}", leave=False), start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=True):
                logits = model(x).squeeze(-1)
                loss = criterion(logits, y) / accum
            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * accum

            if step % accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() >= scale_before:
                    scheduler.step()

        avg_loss = round(running_loss / len(train_loader), 5)
        val_m = eval_loader(model, val_loader, device)
        ep_sec = round(time.perf_counter() - ep_t0, 1)
        history.append({"epoch": epoch, "train_loss": avg_loss, "epoch_seconds": ep_sec, "val": val_m})
        print(
            f"  Epoch {epoch:2d}/{EPOCHS} ({ep_sec:4.1f}s) | loss={avg_loss:.5f} | "
            f"val_acc={val_m['accuracy']:.4f} | val_f1={val_m['f1']:.4f} | "
            f"val_roc={val_m['roc_auc']:.4f} | val_pr={val_m['pr_auc']:.4f}"
        )

        if val_m["pr_auc"] > best_pr_auc:
            best_pr_auc = val_m["pr_auc"]
            best_metrics = val_m
            torch.save(
                {"arch": arch, "img_size": IMG_SIZE, "state_dict": model.state_dict(), "val_metrics": val_m},
                save_dir / "best.pt",
            )
            print(f"    -> Saved best checkpoint to {save_dir / 'best.pt'} (val_pr_auc={best_pr_auc:.4f})")

    total_sec = round(time.perf_counter() - t_start, 1)
    del model, optimizer, scheduler, scaler, train_loader, val_loader
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "arch": arch,
        "checkpoint": str(save_dir / "best.pt"),
        "peak_vram_mb": round(peak_mb, 1),
        "total_train_seconds": total_sec,
        "best_val": best_metrics,
        "history": history,
    }


def main() -> None:
    req = [DATA_DIR / "train.csv", DATA_DIR / "val.csv", DATA_DIR / "test.csv"]
    device = run_preflight(require_cuda=True, min_free_disk_gb=3.0, min_free_vram_mb=2200.0, required_paths=req)

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    cache_map = cache_resized_images([train_df, val_df, test_df])

    runs = {}
    for cfg in CANDIDATES:
        runs[cfg["name"]] = train_one(cfg, train_df, val_df, cache_map, device)

    payload = {
        "device": torch.cuda.get_device_name(0),
        "img_size": IMG_SIZE,
        "epochs": EPOCHS,
        "runs": runs,
    }
    LOG_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Brain 3 training log to {LOG_PATH}")


if __name__ == "__main__":
    main()
