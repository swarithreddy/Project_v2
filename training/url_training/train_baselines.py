"""Milestone 1B-2: Train and benchmark traditional ML URL baselines on Val (Test remains locked)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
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

from shared.preprocessing.url_features import FEATURE_NAMES, extract_url_matrix

DATA_DIR = Path("datasets/processed/url")
MODEL_DIR = Path("models/url")
REPORT_PATH = Path("evaluation/reports/m1_url_baselines_val.json")
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def evaluate(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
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


def main() -> None:
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")

    print(f"Extracting {len(FEATURE_NAMES)} lexical URL features (Train={len(train_df)}, Val={len(val_df)})...")
    t0 = time.perf_counter()
    X_tr = extract_url_matrix(train_df["url"].tolist())
    y_tr = train_df["label"].to_numpy(dtype=np.int32)
    X_va = extract_url_matrix(val_df["url"].tolist())
    y_va = val_df["label"].to_numpy(dtype=np.int32)
    hp_mask = val_df["is_homepage"].to_numpy() == 1
    print(f"Feature extraction completed in {time.perf_counter() - t0:.1f}s")

    models = {
        "random_forest": RandomForestClassifier(n_estimators=200, max_depth=24, n_jobs=-1, random_state=42),
        "xgboost": xgb.XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, eval_metric="logloss", random_state=42, n_jobs=-1,
        ),
        "lightgbm": lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8,
            colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1,
        ),
    }

    results: dict[str, Any] = {"feature_count": len(FEATURE_NAMES), "feature_names": FEATURE_NAMES, "models": {}}
    print("\n=== BRAIN 2: URL ML BASELINES (VALIDATION SPLIT - DOMAIN DISJOINT) ===")
    print(f"{'Model':15s} | {'Slice':10s} | {'Acc':6s} | {'Prec':6s} | {'Rec':6s} | {'F1':6s} | {'PR-AUC':6s} | {'FPR':6s} | {'Brier':7s} | {'ms/1k':6s}")
    print("-" * 105)

    for name, clf in models.items():
        fit_t0 = time.perf_counter()
        clf.fit(X_tr, y_tr)
        fit_s = round(time.perf_counter() - fit_t0, 2)

        inf_t0 = time.perf_counter()
        probs = clf.predict_proba(X_va)[:, 1]
        ms_per_1k = round((time.perf_counter() - inf_t0) * 1000.0 / (len(X_va) / 1000.0), 2)

        m_all = evaluate(y_va, probs)
        m_hp = evaluate(y_va[hp_mask], probs[hp_mask])

        results["models"][name] = {
            "train_seconds": fit_s,
            "val_inference_ms_per_1k": ms_per_1k,
            "val_all": m_all,
            "val_homepage_only": m_hp,
        }
        joblib.dump(clf, MODEL_DIR / f"{name}_url_baseline.pkl")

        for slice_name, m in [("All Val", m_all), ("Homepage", m_hp)]:
            print(
                f"{name:15s} | {slice_name:10s} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} "
                f"| {m['f1']:.4f} | {m['pr_auc']:.4f} | {m['fpr']:.4f} | {m['brier']:.5f} | {ms_per_1k:6.2f}"
            )

    REPORT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved baseline models to {MODEL_DIR} and report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
