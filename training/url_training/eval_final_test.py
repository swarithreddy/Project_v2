"""Milestone 1D-2: Final held-out Test benchmark comparing all Brain 2 URL models."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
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
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from shared.preprocessing.url_features import extract_url_matrix

TEST_CSV = Path("datasets/processed/url/test.csv")
ZEROSHOT_ID = "CrabInHoney/urlbert-tiny-v4-phishing-classifier"
FINETUNED_DIR = Path("models/url/urlbert_tiny_finetuned")
REPORT_PATH = Path("evaluation/reports/m1_url_final_test_benchmark.json")


def evaluate(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "fpr": round(fpr, 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 5),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


@torch.no_grad()
def predict_hf(model_source: str | Path, urls: list[str], device: torch.device, batch_size: int = 256) -> tuple[np.ndarray, float]:
    tokenizer = AutoTokenizer.from_pretrained(model_source)
    model = AutoModelForSequenceClassification.from_pretrained(model_source).to(device).eval()
    max_len = int(getattr(model.config, "max_position_embeddings", 64))
    use_amp = device.type == "cuda"

    all_probs = np.empty(len(urls), dtype=np.float32)
    t0 = time.perf_counter()
    for start in range(0, len(urls), batch_size):
        batch = urls[start : start + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(**enc).logits
        all_probs[start : start + len(batch)] = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
    if use_amp:
        torch.cuda.synchronize()
    ms_per_1k = round((time.perf_counter() - t0) * 1000.0 / (len(urls) / 1000.0), 2)
    return all_probs, ms_per_1k


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    test_df = pd.read_csv(TEST_CSV)
    urls = test_df["url"].astype(str).tolist()
    y_te = test_df["label"].to_numpy(dtype=np.int32)

    hp_mask = test_df["is_homepage"].to_numpy() == 1
    https_mask = test_df["url"].astype(str).str.lower().str.startswith("https://").to_numpy()
    www_mask = test_df["url"].astype(str).str.lower().str.contains(r"^https?://www\.", regex=True).to_numpy()

    hard_mask = hp_mask & https_mask
    ultra_hard_mask = hard_mask & www_mask

    print(
        f"Held-Out Test slices -> All: {len(y_te)} | HTTPS+HP: {int(hard_mask.sum())} "
        f"(phish={int(y_te[hard_mask].sum())}, legit={int((y_te[hard_mask]==0).sum())}) | "
        f"Ultra-Hard (HTTPS+HP+WWW): {int(ultra_hard_mask.sum())} "
        f"(phish={int(y_te[ultra_hard_mask].sum())}, legit={int((y_te[ultra_hard_mask]==0).sum())})"
    )

    X_te = extract_url_matrix(urls)
    preds_map: dict[str, tuple[np.ndarray, float]] = {}

    for name in ("random_forest", "xgboost", "lightgbm"):
        clf = joblib.load(f"models/url/{name}_url_baseline.pkl")
        t0 = time.perf_counter()
        p = clf.predict_proba(X_te)[:, 1]
        ms_per_1k = round((time.perf_counter() - t0) * 1000.0 / (len(urls) / 1000.0), 2)
        preds_map[name] = (p, ms_per_1k)

    preds_map["urlbert_zeroshot"] = predict_hf(ZEROSHOT_ID, urls, device)
    preds_map["urlbert_finetuned"] = predict_hf(FINETUNED_DIR, urls, device)

    slices = [
        ("All Test", np.ones(len(y_te), dtype=bool)),
        ("HTTPS+HP", hard_mask),
        ("HTTPS+HP+WWW", ultra_hard_mask),
    ]

    print("\n=== BRAIN 2 (URL): FINAL HELD-OUT TEST BENCHMARK (DOMAIN-DISJOINT) ===")
    print(f"{'Model':18s} | {'Slice':12s} | {'Acc':6s} | {'Prec':6s} | {'Rec':6s} | {'F1':6s} | {'PR-AUC':6s} | {'FPR':6s} | {'Brier':7s} | {'ms/1k':6s}")
    print("-" * 112)

    report: dict[str, Any] = {"device": dev_name, "test_rows": int(len(y_te)), "models": {}}
    for name, (probs, ms_per_1k) in preds_map.items():
        report["models"][name] = {"inference_ms_per_1k": ms_per_1k, "slices": {}}
        for s_name, mask in slices:
            m = evaluate(y_te[mask], probs[mask])
            report["models"][name]["slices"][s_name] = m
            print(
                f"{name:18s} | {s_name:12s} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} "
                f"| {m['f1']:.4f} | {m['pr_auc']:.4f} | {m['fpr']:.4f} | {m['brier']:.5f} | {ms_per_1k:6.2f}"
            )

    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved final Brain 2 held-out test report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
