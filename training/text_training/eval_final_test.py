"""Milestone 2C-2: Final held-out Test benchmark + Modern OOD generalization probe for all 5 Brain 1 models."""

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

TEST_CSV = Path("datasets/processed/text/test.csv")
REPORT_PATH = Path("evaluation/reports/m2_text_final_test_benchmark.json")
ZEROSHOT_ID = "cybersectony/phishing-email-detection-distilbert_v2.4.1"

# 12 modern 2026-style OOD emails (6 legit SaaS/transactional, 6 subtle phishing/BEC) to test era-shift robustness
OOD_MODERN_EMAILS = [
    (0, "Subject: Your GitHub personal access token expires in 7 days\n\nHi, your fine-grained personal access token 'deploy-ci' will expire next Tuesday. You can review or regenerate it from your GitHub Settings page whenever convenient."),
    (0, "Subject: Invoice #4821 from CloudHost Services\n\nThank you for your payment of $14.00 for December hosting. A PDF receipt is attached for your records. No action is required."),
    (0, "Subject: Weekly project standup notes\n\nHi team, here are the notes from Wednesday's sync. We finished the database migration and will review the UI mockups on Friday at 10 AM."),
    (0, "Subject: Your Amazon order has shipped\n\nYour package containing USB-C cables is on its way and expected to arrive Thursday by 8 PM. Track your shipment inside the Amazon app."),
    (0, "Subject: Security digest: New login from Chrome on Windows\n\nWe noticed a sign-in to your Google account from Hyderabad, India. If this was you, you don't need to do anything."),
    (0, "Subject: DocuSign completed: Internship Offer Letter\n\nAll parties have completed signing the document. A copy is stored in your DocuSign archive."),
    (1, "Subject: Action Required: Your Microsoft 365 password expires today\n\nYour corporate mailbox will be deactivated in 2 hours unless you keep your current password by signing in at the verification portal immediately."),
    (1, "Subject: Urgent wire transfer needed before 4 PM\n\nHi, I am stuck in a board meeting and cannot take calls. Please process an urgent vendor payment of $4,850 today and send me the confirmation receipt."),
    (1, "Subject: Unusual activity detected on your bank account\n\nWe temporarily restricted your debit card due to an unauthorized purchase. Confirm your identity and card PIN now to restore access."),
    (1, "Subject: Final Notice: Package held at customs - pay $2.99 fee\n\nYour parcel cannot be delivered because of an unpaid customs duty. Enter your billing details within 24 hours or the shipment will be returned."),
    (1, "Subject: Shared Document: Q4_Bonus_Allocation.pdf\n\nHR has shared an encrypted compensation statement with you. Sign in with your work email credentials to unlock and view the spreadsheet."),
    (1, "Subject: PayPal Account Limited - Verify Within 12 Hours\n\nWe detected suspicious login attempts. Update your billing address and confirm your bank routing number immediately to avoid permanent suspension."),
]


def evaluate(y_true: np.ndarray, probs: np.ndarray, hard_ham_mask: np.ndarray | None = None, threshold: float = 0.5) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    out = {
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
    if hard_ham_mask is not None and hard_ham_mask.any():
        out["hard_ham_fpr"] = round(float(preds[hard_ham_mask].mean()), 4)
    return out


@torch.no_grad()
def predict_hf(
    model_source: str | Path,
    texts: list[str],
    device: torch.device,
    max_len: int = 256,
    batch_size: int = 32,
) -> tuple[np.ndarray, float]:
    tokenizer = AutoTokenizer.from_pretrained(model_source)
    model = AutoModelForSequenceClassification.from_pretrained(model_source).to(device).eval()
    use_amp = device.type == "cuda"

    all_probs = np.empty(len(texts), dtype=np.float32)
    t0 = time.perf_counter()
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(**enc).logits
        all_probs[start : start + len(batch)] = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
    if use_amp:
        torch.cuda.synchronize()
    ms_per_100 = round((time.perf_counter() - t0) * 1000.0 / (len(texts) / 100.0), 2)

    del model
    gc.collect()
    if use_amp:
        torch.cuda.empty_cache()
    return all_probs, ms_per_100


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    test_df = pd.read_csv(TEST_CSV)
    texts_te = test_df["text"].fillna("").tolist()
    y_te = test_df["label"].to_numpy(np.int32)
    hh_mask = (test_df["subgroup"] == "sa_hard_ham").to_numpy()

    ood_y = np.array([lbl for lbl, _ in OOD_MODERN_EMAILS], dtype=np.int32)
    ood_texts = [txt for _, txt in OOD_MODERN_EMAILS]

    model_specs = [
        ("tfidf_logreg", "sklearn", "models/text/tfidf_logreg_baseline.pkl"),
        ("tfidf_lightgbm", "sklearn", "models/text/tfidf_lgbm_baseline.pkl"),
        ("cybersectony_zeroshot", "hf", ZEROSHOT_ID),
        ("cybersectony_finetuned", "hf", "models/text/cybersectony_finetuned"),
        ("distilbert_general_ft", "hf", "models/text/distilbert_general_finetuned"),
    ]

    print(f"=== BRAIN 1 (TEXT): FINAL HELD-OUT TEST BENCHMARK (n={len(y_te)}, hard_ham={int(hh_mask.sum())}) ===")
    print(f"{'Model':24s} | {'Acc':6s} | {'Prec':6s} | {'Rec':6s} | {'F1':6s} | {'PR-AUC':6s} | {'FPR':6s} | {'HH-FPR':6s} | {'Brier':7s} | {'OOD-Acc':7s} | {'ms/100':6s}")
    print("-" * 124)

    report: dict[str, Any] = {"device": dev_name, "test_rows": int(len(y_te)), "models": {}}
    for name, kind, src in model_specs:
        if kind == "sklearn":
            pipe = joblib.load(src)
            t0 = time.perf_counter()
            probs = pipe.predict_proba(texts_te)[:, 1]
            ms_100 = round((time.perf_counter() - t0) * 1000.0 / (len(texts_te) / 100.0), 2)
            ood_probs = pipe.predict_proba(ood_texts)[:, 1]
        else:
            probs, ms_100 = predict_hf(src, texts_te, device)
            ood_probs, _ = predict_hf(src, ood_texts, device)

        m_test = evaluate(y_te, probs, hh_mask)
        m_ood = evaluate(ood_y, ood_probs)
        report["models"][name] = {
            "ms_per_100_emails": ms_100,
            "held_out_test": m_test,
            "ood_modern_probe": m_ood,
        }
        print(
            f"{name:24s} | {m_test['accuracy']:.4f} | {m_test['precision']:.4f} | {m_test['recall']:.4f} "
            f"| {m_test['f1']:.4f} | {m_test['pr_auc']:.4f} | {m_test['fpr']:.4f} | {m_test.get('hard_ham_fpr', 0.0):.4f} "
            f"| {m_test['brier']:.5f} | {m_ood['accuracy']:7.4f} | {ms_100:6.2f}"
        )

    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Brain 1 final held-out test report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
