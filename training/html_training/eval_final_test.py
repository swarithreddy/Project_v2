"""Milestone 3D-2: Final held-out Test benchmark comparing all Brain 4 (HTML) models on Phish360."""

from __future__ import annotations

import gc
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

from shared.preprocessing.html_features import extract_html_matrix, prune_html_for_transformer

TEST_PARQUET = Path("datasets/processed/web/test.parquet")
CODEBERT_DIR = Path("models/html/codebert_finetuned")
REPORT_PATH = Path("evaluation/reports/m3_html_final_test_benchmark.json")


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
def predict_codebert(pruned_htmls: list[str], device: torch.device, max_len: int = 256, batch_size: int = 16) -> tuple[np.ndarray, float]:
    tokenizer = AutoTokenizer.from_pretrained(CODEBERT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(CODEBERT_DIR).to(device).eval()
    use_amp = device.type == "cuda"

    all_probs = np.empty(len(pruned_htmls), dtype=np.float32)
    t0 = time.perf_counter()
    for start in range(0, len(pruned_htmls), batch_size):
        batch = pruned_htmls[start : start + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(**enc).logits
        all_probs[start : start + len(batch)] = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
    if use_amp:
        torch.cuda.synchronize()
    ms_100 = round((time.perf_counter() - t0) * 1000.0 / (len(pruned_htmls) / 100.0), 2)

    del model
    gc.collect()
    if use_amp:
        torch.cuda.empty_cache()
    return all_probs, ms_100


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    test_df = pd.read_parquet(TEST_PARQUET, columns=["url", "label", "full_html"])
    htmls = test_df["full_html"].astype(str).tolist()
    urls = test_df["url"].astype(str).tolist()
    y_te = test_df["label"].to_numpy(np.int32)

    X_te = extract_html_matrix(htmls, urls)
    pruned_te = [prune_html_for_transformer(h[:150000]) for h in htmls]

    preds_map: dict[str, tuple[np.ndarray, float]] = {}
    for name in ("random_forest", "xgboost", "lightgbm"):
        clf = joblib.load(f"models/html/{name}_html_baseline.pkl")
        t0 = time.perf_counter()
        p = clf.predict_proba(X_te)[:, 1]
        ms_100 = round((time.perf_counter() - t0) * 1000.0 / (len(X_te) / 100.0), 2)
        preds_map[f"{name}_dom"] = (p, ms_100)

    preds_map["codebert_finetuned"] = predict_codebert(pruned_te, device)

    print(f"\n=== BRAIN 4 (HTML): FINAL HELD-OUT TEST BENCHMARK (DOMAIN-DISJOINT, n={len(y_te)}) ===")
    print(f"{'Model':20s} | {'Acc':6s} | {'Prec':6s} | {'Rec':6s} | {'F1':6s} | {'ROC-AUC':7s} | {'PR-AUC':6s} | {'FPR':6s} | {'Brier':7s} | {'ms/100':7s}")
    print("-" * 108)

    report: dict[str, Any] = {"device": dev_name, "test_rows": int(len(y_te)), "models": {}}
    for name, (probs, ms_100) in preds_map.items():
        m = evaluate(y_te, probs)
        report["models"][name] = {"inference_ms_per_100": ms_100, "test_metrics": m}
        print(
            f"{name:20s} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} "
            f"| {m['roc_auc']:7.4f} | {m['pr_auc']:.4f} | {m['fpr']:.4f} | {m['brier']:.5f} | {ms_100:7.2f}"
        )

    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Brain 4 final held-out test report to {REPORT_PATH}")


if __name__ == "__main__":
    main()

