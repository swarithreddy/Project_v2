"""Milestone 2B-2: Benchmark TF-IDF + LR/LightGBM baselines vs. Zero-Shot cybersectony DistilBERT on Val."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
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
from sklearn.pipeline import FeatureUnion, Pipeline
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DATA_DIR = Path("datasets/processed/text")
MODEL_DIR = Path("models/text")
REPORT_PATH = Path("evaluation/reports/m2_text_val_baselines_zeroshot.json")
SPECIALIZED_ID = "cybersectony/phishing-email-detection-distilbert_v2.4.1"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def evaluate(y_true: np.ndarray, probs: np.ndarray, hard_ham_mask: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    hh_fpr = float(preds[hard_ham_mask].mean()) if hard_ham_mask.any() else 0.0
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "fpr": round(fpr, 4),
        "hard_ham_fpr": round(hh_fpr, 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 5),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def detect_phish_indices(id2label: dict[int, str], tokenizer, model, device: torch.device, max_len: int) -> list[int]:
    named = [int(i) for i, lbl in id2label.items() if "phish" in str(lbl).lower() or "spam" in str(lbl).lower()]
    if named:
        return named
    sanity = [
        "Subject: Lunch tomorrow?\n\nHey, are we still meeting at 1pm near the library?",
        "Subject: URGENT Account Suspended\n\nVerify your PayPal password immediately or your bank account will be locked.",
    ]
    enc = tokenizer(sanity, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()
    return [int(np.argmax(probs[1] - probs[0]))]


@torch.no_grad()
def predict_zeroshot(texts: list[str], device: torch.device, batch_size: int = 32) -> tuple[np.ndarray, float, dict[str, Any]]:
    tokenizer = AutoTokenizer.from_pretrained(SPECIALIZED_ID)
    model = AutoModelForSequenceClassification.from_pretrained(SPECIALIZED_ID).to(device).eval()
    max_len = min(512, int(getattr(model.config, "max_position_embeddings", 512)))
    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    phish_idxs = detect_phish_indices(id2label, tokenizer, model, device, max_len)

    # 2-email sanity check
    sanity = [
        "Subject: Lunch tomorrow?\n\nHey, are we still meeting at 1pm near the library?",
        "Subject: URGENT Account Suspended\n\nVerify your PayPal password immediately or your bank account will be locked.",
    ]
    s_enc = tokenizer(sanity, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
    s_probs = torch.softmax(model(**s_enc).logits.float(), dim=-1)[:, phish_idxs].sum(dim=-1).cpu().numpy()
    print(f"Specialized id2label: {id2label} | phish_indices={phish_idxs}")
    print(f"Sanity check -> legit email: {s_probs[0]:.4f} | phish email: {s_probs[1]:.4f}")

    use_amp = device.type == "cuda"
    all_probs = np.empty(len(texts), dtype=np.float32)
    t0 = time.perf_counter()
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(**enc).logits
        probs = torch.softmax(logits.float(), dim=-1)[:, phish_idxs].sum(dim=-1).cpu().numpy()
        all_probs[start : start + len(batch)] = probs
    if use_amp:
        torch.cuda.synchronize()
    ms_per_100 = round((time.perf_counter() - t0) * 1000.0 / (len(texts) / 100.0), 2)
    return all_probs, ms_per_100, {"id2label": id2label, "phish_indices": phish_idxs, "max_len": max_len}


def build_tfidf() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=25000, sublinear_tf=True, min_df=2)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=15000, sublinear_tf=True, min_df=3)),
    ])


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Device: {device} ({dev_name})")

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")

    X_tr_txt = train_df["text"].fillna("").tolist()
    y_tr = train_df["label"].to_numpy(np.int32)
    X_va_txt = val_df["text"].fillna("").tolist()
    y_va = val_df["label"].to_numpy(np.int32)
    hh_mask = (val_df["subgroup"] == "sa_hard_ham").to_numpy()

    vec = build_tfidf()
    X_tr_vec = vec.fit_transform(X_tr_txt)
    X_va_vec = vec.transform(X_va_txt)

    lr_clf = LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced", random_state=42)
    lr_clf.fit(X_tr_vec, y_tr)
    t0 = time.perf_counter()
    lr_probs = lr_clf.predict_proba(X_va_vec)[:, 1]
    lr_ms = round((time.perf_counter() - t0) * 1000.0 / (len(X_va_txt) / 100.0), 2)
    joblib.dump(Pipeline([("tfidf", vec), ("clf", lr_clf)]), MODEL_DIR / "tfidf_logreg_baseline.pkl")

    lgb_clf = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8,
        colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1,
    )
    lgb_clf.fit(X_tr_vec, y_tr)
    t0 = time.perf_counter()
    lgb_probs = lgb_clf.predict_proba(X_va_vec)[:, 1]
    lgb_ms = round((time.perf_counter() - t0) * 1000.0 / (len(X_va_txt) / 100.0), 2)
    joblib.dump(Pipeline([("tfidf", vec), ("clf", lgb_clf)]), MODEL_DIR / "tfidf_lgbm_baseline.pkl")

    print(f"\nLoading {SPECIALIZED_ID} ...")
    zs_probs, zs_ms, zs_meta = predict_zeroshot(X_va_txt, device)

    results = {}
    print("\n=== BRAIN 1 (TEXT): ML BASELINES VS. ZERO-SHOT CYBERSECTONY DISTILBERT (VAL) ===")
    print(f"{'Model':24s} | {'Acc':6s} | {'Prec':6s} | {'Rec':6s} | {'F1':6s} | {'PR-AUC':6s} | {'FPR':6s} | {'HH-FPR':6s} | {'Brier':7s} | {'ms/100':6s}")
    print("-" * 112)

    for name, probs, ms in [
        ("tfidf_logreg", lr_probs, lr_ms),
        ("tfidf_lightgbm", lgb_probs, lgb_ms),
        ("cybersectony_zeroshot", zs_probs, zs_ms),
    ]:
        m = evaluate(y_va, probs, hh_mask)
        results[name] = {"ms_per_100_emails": ms, "metrics": m}
        print(
            f"{name:24s} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} "
            f"| {m['pr_auc']:.4f} | {m['fpr']:.4f} | {m['hard_ham_fpr']:.4f} | {m['brier']:.5f} | {ms:6.2f}"
        )

    payload = {
        "device": dev_name,
        "val_rows": int(len(y_va)),
        "val_hard_ham_rows": int(hh_mask.sum()),
        "specialized_model_meta": zs_meta,
        "models": results,
    }
    REPORT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Brain 1 validation report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
