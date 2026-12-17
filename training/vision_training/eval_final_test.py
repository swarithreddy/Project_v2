"""Milestone 4C-2: Final held-out Test benchmark for Brain 3 (Vision) on brand-disjoint screenshots."""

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
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from shared.preflight import run_preflight

DATA_DIR = Path("datasets/processed/vision")
CACHE_DIR = DATA_DIR / "cache_256"
REPORT_PATH = Path("evaluation/reports/m4_vision_final_test_benchmark.json")

CHECKPOINTS = [
    ("mobilenetv3_large", Path("models/vision/mobilenetv3_large/best.pt")),
    ("convnext_tiny", Path("models/vision/convnext_tiny/best.pt")),
]


class EvalScreenshotDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_size: int) -> None:
        self.paths = []
        for fname, lp in zip(df["file_name"], df["local_path"]):
            h = hashlib.md5(str(fname).encode("utf-8")).hexdigest()
            cp = CACHE_DIR / f"{h}.jpg"
            self.paths.append(cp if cp.exists() else Path(lp))
        self.tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as im:
            return self.tf(im.convert("RGB"))


def evaluate(y_true: np.ndarray, probs: np.ndarray, hard_neg_mask: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    hn_fpr = float(preds[hard_neg_mask].mean()) if hard_neg_mask.any() else 0.0
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "fpr": round(fpr, 4),
        "hard_neg_fpr": round(hn_fpr, 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 5),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


@torch.no_grad()
def predict_ckpt(ckpt_path: Path, test_df: pd.DataFrame, device: torch.device) -> tuple[np.ndarray, float, str]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ckpt["arch"]
    img_size = int(ckpt.get("img_size", 224))
    model = timm.create_model(arch, pretrained=False, num_classes=1)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device).eval()

    loader = DataLoader(EvalScreenshotDataset(test_df, img_size), batch_size=32, shuffle=False, num_workers=0, pin_memory=True)

    # Warmup 1 batch so timing reflects steady-state GPU inference
    first_x = next(iter(loader)).to(device)
    with torch.amp.autocast("cuda", enabled=True):
        _ = model(first_x)
    torch.cuda.synchronize()

    probs_list = []
    t0 = time.perf_counter()
    for x in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=True):
            logits = model(x).squeeze(-1)
        probs_list.append(torch.sigmoid(logits.float()).cpu().numpy())
    torch.cuda.synchronize()
    ms_100 = round((time.perf_counter() - t0) * 1000.0 / (len(test_df) / 100.0), 2)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return np.concatenate(probs_list), ms_100, arch


def main() -> None:
    req = [DATA_DIR / "test.csv"] + [p for _, p in CHECKPOINTS]
    device = run_preflight(require_cuda=True, min_free_disk_gb=1.0, min_free_vram_mb=1500.0, required_paths=req)

    test_df = pd.read_csv(DATA_DIR / "test.csv")
    y_te = test_df["label"].to_numpy(np.int32)
    hard_types = {"login", "signup", "checkout", "dashboard"}
    hard_neg_mask = ((test_df["label"] == 0) & (test_df["page_type_clean"].isin(hard_types))).to_numpy()

    print(f"=== BRAIN 3 (VISION): FINAL HELD-OUT TEST BENCHMARK (n={len(y_te)}, hard_neg_legit={int(hard_neg_mask.sum())}) ===")
    print(f"{'Model':20s} | {'Acc':6s} | {'Prec':6s} | {'Rec':6s} | {'F1':6s} | {'ROC-AUC':7s} | {'PR-AUC':6s} | {'FPR':6s} | {'HN-FPR':6s} | {'Brier':7s} | {'ms/100':6s}")
    print("-" * 116)

    report: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0),
        "test_rows": int(len(y_te)),
        "hard_neg_legit_count": int(hard_neg_mask.sum()),
        "models": {},
    }
    for name, ckpt_path in CHECKPOINTS:
        probs, ms_100, arch = predict_ckpt(ckpt_path, test_df, device)
        m = evaluate(y_te, probs, hard_neg_mask)
        report["models"][name] = {"arch": arch, "ms_per_100_images": ms_100, "test_metrics": m}
        print(
            f"{name:20s} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} "
            f"| {m['roc_auc']:7.4f} | {m['pr_auc']:.4f} | {m['fpr']:.4f} | {m['hard_neg_fpr']:.4f} "
            f"| {m['brier']:.5f} | {ms_100:6.2f}"
        )

    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Brain 3 final held-out test report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
