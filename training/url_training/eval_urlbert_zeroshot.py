"""Milestone 1C: Zero-shot evaluation of CrabInHoney/urlbert-tiny-v4-phishing-classifier on Val."""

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

from shared.preprocessing.url_features import FEATURE_NAMES, extract_url_matrix

MODEL_ID = "CrabInHoney/urlbert-tiny-v4-phishing-classifier"
VAL_CSV = Path("datasets/processed/url/val.csv")
REPORT_PATH = Path("evaluation/reports/m1_urlbert_zeroshot_val.json")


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


def detect_phish_index(id2label: dict[int, str], tokenizer, model, device: torch.device) -> int:
    for idx, name in id2label.items():
        if any(k in str(name).lower() for k in ("phish", "malicious", "bad", "spam")):
            return int(idx)
    # Fallback sanity check on unambiguous URLs
    sanity = ["https://www.google.com", "http://paypal-secure-verify-login.xyz/account/update"]
    enc = tokenizer(sanity, padding=True, truncation=True, max_length=int(getattr(model.config, "max_position_embeddings", 64)), return_tensors="pt").to(device)
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()
    # Phishing class should score higher on sanity[1] than sanity[0]
    diffs = probs[1] - probs[0]
    return int(np.argmax(diffs))


def predict_urlbert(urls: list[str], tokenizer, model, device: torch.device, phish_idx: int, batch_size: int = 256) -> tuple[np.ndarray, float]:
    all_probs = np.empty(len(urls), dtype=np.float32)
    use_amp = device.type == "cuda"
    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(urls), batch_size):
            batch = urls[start : start + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=int(getattr(model.config, "max_position_embeddings", 64)), return_tensors="pt")
            enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(**enc).logits
            probs = torch.softmax(logits.float(), dim=-1)[:, phish_idx].cpu().numpy()
            all_probs[start : start + len(batch)] = probs
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms_per_1k = round((time.perf_counter() - t0) * 1000.0 / (len(urls) / 1000.0), 2)
    return all_probs, elapsed_ms_per_1k


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Device: {device} ({dev_name})")

    val_df = pd.read_csv(VAL_CSV)
    urls = val_df["url"].astype(str).tolist()
    y_va = val_df["label"].to_numpy(dtype=np.int32)
    hp_mask = val_df["is_homepage"].to_numpy() == 1
    https_mask = val_df["url"].astype(str).str.lower().str.startswith("https://").to_numpy()
    hard_mask = hp_mask & https_mask
    print(f"Val slices -> All: {len(y_va)} | Homepage: {int(hp_mask.sum())} | Hard (HTTPS+Homepage): {int(hard_mask.sum())} (phish={int(y_va[hard_mask].sum())}, legit={int((y_va[hard_mask]==0).sum())})")

    print(f"\nLoading {MODEL_ID} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).to(device).eval()
    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    phish_idx = detect_phish_index(id2label, tokenizer, model, device)
    print(f"Model id2label: {id2label} | Selected phishing class index: {phish_idx}")

    # Sanity check on 2 clear URLs
    sanity_urls = ["https://www.google.com", "http://paypal-secure-verify-login.xyz/account/update"]
    s_probs, _ = predict_urlbert(sanity_urls, tokenizer, model, device, phish_idx, batch_size=2)
    print(f"Sanity check -> google.com: {s_probs[0]:.4f} | fake paypal: {s_probs[1]:.4f}")

    # Full Val inference
    ub_probs, ub_ms = predict_urlbert(urls, tokenizer, model, device, phish_idx, batch_size=256)

    # Compare against saved XGBoost & LightGBM baselines on the exact same 3 slices
    X_va = extract_url_matrix(urls)
    xgb_clf = joblib.load("models/url/xgboost_url_baseline.pkl")
    lgb_clf = joblib.load("models/url/lightgbm_url_baseline.pkl")
    xgb_probs = xgb_clf.predict_proba(X_va)[:, 1]
    lgb_probs = lgb_clf.predict_proba(X_va)[:, 1]

    # Top 8 XGBoost feature importances to expose shortcut reliance
    top_feats = sorted(
        zip(FEATURE_NAMES, [round(float(x), 4) for x in xgb_clf.feature_importances_]),
        key=lambda kv: kv[1],
        reverse=True,
    )[:8]

    slices = [("All Val", np.ones(len(y_va), dtype=bool)), ("Homepage", hp_mask), ("HTTPS+HP", hard_mask)]
    candidates = [
        ("urlbert_zeroshot", ub_probs, ub_ms),
        ("xgboost_baseline", xgb_probs, None),
        ("lightgbm_baseline", lgb_probs, None),
    ]

    print("\n=== BRAIN 2: ZERO-SHOT URLBERT-TINY VS. ML BASELINES (VALIDATION) ===")
    print(f"{'Model':18s} | {'Slice':10s} | {'Acc':6s} | {'Prec':6s} | {'Rec':6s} | {'F1':6s} | {'PR-AUC':6s} | {'FPR':6s} | {'Brier':7s}")
    print("-" * 102)

    report: dict[str, Any] = {
        "model_id": MODEL_ID,
        "device": dev_name,
        "id2label": id2label,
        "phish_index": phish_idx,
        "urlbert_inference_ms_per_1k": ub_ms,
        "top_xgboost_feature_importances": top_feats,
        "results": {},
    }

    for name, probs, _ in candidates:
        report["results"][name] = {}
        for s_name, mask in slices:
            m = evaluate(y_va[mask], probs[mask])
            report["results"][name][s_name] = m
            print(
                f"{name:18s} | {s_name:10s} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} "
                f"| {m['f1']:.4f} | {m['pr_auc']:.4f} | {m['fpr']:.4f} | {m['brier']:.5f}"
            )

    print(f"\nURLBERT-tiny throughput on {dev_name}: {ub_ms:.2f} ms / 1k URLs")
    print("Top 8 XGBoost Feature Importances:", top_feats)

    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report to {REPORT_PATH}")


if __name__ == "__main__":
    main()

