"""Milestone 5B: Per-brain Platt calibration (ECE/Brier) + Paired Multimodal Fusion & Ablation Benchmark."""

from __future__ import annotations

import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from scipy.optimize import minimize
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
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from shared.preflight import run_preflight
from shared.preprocessing.html_features import extract_html_matrix, prune_html_for_transformer

FUSION_CONFIG_PATH = Path("models/fusion/phishguard_fusion_config.json")
REPORT_PATH = Path("evaluation/reports/m5_calibration_and_fusion_benchmark.json")
VISION_CACHE_DIR = Path("datasets/processed/vision/cache_256")


def prob_to_logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(probs[mask].mean()))
    return round(float(ece), 5)


def fit_platt(probs_val: np.ndarray, y_val: np.ndarray, l2_reg: float = 1e-3) -> dict[str, float]:
    """Fit regularized Platt scaling sigmoid(a * logit(p) + b) on validation split."""
    z = prob_to_logit(probs_val)
    y = y_val.astype(np.float64)

    def nll(params: np.ndarray) -> float:
        a, b = params[0], params[1]
        pred = sigmoid(a * z + b)
        eps = 1e-12
        loss = -np.mean(y * np.log(pred + eps) + (1.0 - y) * np.log(1.0 - pred + eps))
        reg = l2_reg * ((a - 1.0) ** 2 + b**2)
        return float(loss + reg)

    res = minimize(nll, x0=np.array([1.0, 0.0]), method="BFGS")
    a, b = float(max(res.x[0], 0.05)), float(res.x[1])
    return {"a": round(a, 6), "b": round(b, 6)}


def apply_platt(probs: np.ndarray, cal: dict[str, float]) -> np.ndarray:
    return sigmoid(cal["a"] * prob_to_logit(probs) + cal["b"])


def find_best_f1_threshold(probs_val: np.ndarray, y_val: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.15, 0.85, 71):
        f1 = f1_score(y_val, (probs_val >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = float(f1), float(t)
    return round(best_t, 3)


def eval_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
    hard_neg_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    out = {
        "threshold": round(float(threshold), 3),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "fpr": round(fpr, 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 5),
        "ece": compute_ece(y_true, probs),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    if hard_neg_mask is not None and hard_neg_mask.any():
        out["hard_neg_fpr"] = round(float(preds[hard_neg_mask].mean()), 4)
    return out


@torch.no_grad()
def predict_hf(
    model_dir: str | Path,
    texts: list[str],
    device: torch.device,
    max_len: int = 256,
    batch_size: int = 32,
    desc: str = "HF Infer",
) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    pos_limit = getattr(model.config, "max_position_embeddings", max_len)
    if getattr(model.config, "model_type", "") in ("roberta", "camembert", "xlm-roberta"):
        pos_limit -= 2
    eff_max_len = min(max_len, pos_limit)
    all_probs = np.empty(len(texts), dtype=np.float32)

    for start in tqdm(range(0, len(texts), batch_size), desc=desc, leave=False):
        batch = texts[start : start + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=eff_max_len, return_tensors="pt")
        enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        with torch.amp.autocast("cuda", enabled=True):
            logits = model(**enc).logits.float()
        if logits.shape[-1] == 1:
            p = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
        else:
            p = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        all_probs[start : start + len(batch)] = p

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return all_probs


class _ImgDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_size: int) -> None:
        self.paths = []
        for fname, lp in zip(df["file_name"], df["local_path"]):
            h = hashlib.md5(str(fname).encode("utf-8")).hexdigest()
            cp = VISION_CACHE_DIR / f"{h}.jpg"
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


@torch.no_grad()
def predict_vision(ckpt_path: Path, df: pd.DataFrame, device: torch.device) -> np.ndarray:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ckpt["arch"]
    img_size = int(ckpt.get("img_size", 224))
    model = timm.create_model(arch, pretrained=False, num_classes=1)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device).eval()

    loader = DataLoader(_ImgDataset(df, img_size), batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
    probs_list = []
    for x in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=True):
            logits = model(x).squeeze(-1)
        probs_list.append(torch.sigmoid(logits.float()).cpu().numpy())

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return np.concatenate(probs_list)


def print_table(title: str, rows: list[tuple[str, dict[str, Any]]], show_hn: bool = False) -> None:
    print(f"\n=== {title} ===")
    if show_hn:
        print(f"{'Model':30s} | {'Thr':5s} | {'Acc':6s} | {'Prec':6s} | {'Rec':6s} | {'F1':6s} | {'ROC':6s} | {'PR':6s} | {'FPR':6s} | {'HN-FPR':6s} | {'Brier':7s} | {'ECE':7s}")
        print("-" * 124)
    else:
        print(f"{'Model':30s} | {'Thr':5s} | {'Acc':6s} | {'Prec':6s} | {'Rec':6s} | {'F1':6s} | {'ROC':6s} | {'PR':6s} | {'FPR':6s} | {'Brier':7s} | {'ECE':7s}")
        print("-" * 115)
    for name, m in rows:
        base = (
            f"{name:30s} | {m['threshold']:5.3f} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} "
            f"| {m['f1']:.4f} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['fpr']:.4f}"
        )
        if show_hn:
            print(f"{base} | {m.get('hard_neg_fpr', 0.0):.4f} | {m['brier']:.5f} | {m['ece']:.5f}")
        else:
            print(f"{base} | {m['brier']:.5f} | {m['ece']:.5f}")


def main() -> None:
    req_paths = [
        "models/url/urlbert_tiny_finetuned",
        "models/text/distilbert_general_finetuned",
        "models/html/codebert_finetuned",
        "models/html/lightgbm_html_baseline.pkl",
        "models/vision/convnext_tiny/best.pt",
        "datasets/processed/text/val.csv",
        "datasets/processed/text/test.csv",
        "datasets/processed/web/val.parquet",
        "datasets/processed/web/test.parquet",
        "datasets/processed/vision/val.csv",
        "datasets/processed/vision/test.csv",
    ]
    device = run_preflight(require_cuda=True, min_free_disk_gb=2.0, min_free_vram_mb=1800.0, required_paths=req_paths)
    t_all = time.perf_counter()

    # ------------------------------------------------------------------
    # 1. BRAIN 1 (TEXT): Platt Calibration on Text Val -> Test
    # ------------------------------------------------------------------
    print("[1/4] Calibrating Brain 1 (Text: distilbert_general_finetuned)...")
    txt_val = pd.read_csv("datasets/processed/text/val.csv")
    txt_test = pd.read_csv("datasets/processed/text/test.csv")
    p_txt_va = predict_hf("models/text/distilbert_general_finetuned", txt_val["text"].fillna("").tolist(), device, max_len=256, batch_size=32, desc="Text Val")
    p_txt_te = predict_hf("models/text/distilbert_general_finetuned", txt_test["text"].fillna("").tolist(), device, max_len=256, batch_size=32, desc="Text Test")
    cal_text = fit_platt(p_txt_va, txt_val["label"].to_numpy(np.int32))
    p_txt_te_cal = apply_platt(p_txt_te, cal_text)
    y_txt_te = txt_test["label"].to_numpy(np.int32)

    # ------------------------------------------------------------------
    # 2. TRACK A: PHISH360 PAIRED WEB FUSION (URL + CODEBERT + DOM LGBM)
    # ------------------------------------------------------------------
    print("[2/4] Scoring Phish360 paired splits (URLBERT-tiny + CodeBERT + LightGBM-DOM)...")
    web_val = pd.read_parquet("datasets/processed/web/val.parquet", columns=["url", "label", "full_html"])
    web_test = pd.read_parquet("datasets/processed/web/test.parquet", columns=["url", "label", "full_html"])
    y_web_va = web_val["label"].to_numpy(np.int32)
    y_web_te = web_test["label"].to_numpy(np.int32)

    p_url_web_va = predict_hf("models/url/urlbert_tiny_finetuned", web_val["url"].astype(str).tolist(), device, max_len=128, batch_size=64, desc="URL Web Val")
    p_url_web_te = predict_hf("models/url/urlbert_tiny_finetuned", web_test["url"].astype(str).tolist(), device, max_len=128, batch_size=64, desc="URL Web Test")

    pruned_va = [prune_html_for_transformer(h[:150000]) for h in tqdm(web_val["full_html"].astype(str).tolist(), desc="Prune Web Val", leave=False)]
    pruned_te = [prune_html_for_transformer(h[:150000]) for h in tqdm(web_test["full_html"].astype(str).tolist(), desc="Prune Web Test", leave=False)]
    p_cb_va = predict_hf("models/html/codebert_finetuned", pruned_va, device, max_len=256, batch_size=16, desc="CodeBERT Val")
    p_cb_te = predict_hf("models/html/codebert_finetuned", pruned_te, device, max_len=256, batch_size=16, desc="CodeBERT Test")

    lgbm_dom = joblib.load("models/html/lightgbm_html_baseline.pkl")
    X_dom_va = extract_html_matrix(web_val["full_html"].astype(str).tolist(), web_val["url"].astype(str).tolist())
    X_dom_te = extract_html_matrix(web_test["full_html"].astype(str).tolist(), web_test["url"].astype(str).tolist())
    p_dom_va = lgbm_dom.predict_proba(X_dom_va)[:, 1]
    p_dom_te = lgbm_dom.predict_proba(X_dom_te)[:, 1]

    # Fit per-brain Platt calibrators on Phish360 Val
    cal_url = fit_platt(p_url_web_va, y_web_va)
    cal_codebert = fit_platt(p_cb_va, y_web_va)
    cal_dom = fit_platt(p_dom_va, y_web_va)

    p_url_web_va_c, p_url_web_te_c = apply_platt(p_url_web_va, cal_url), apply_platt(p_url_web_te, cal_url)
    p_cb_va_c, p_cb_te_c = apply_platt(p_cb_va, cal_codebert), apply_platt(p_cb_te, cal_codebert)
    p_dom_va_c, p_dom_te_c = apply_platt(p_dom_va, cal_dom), apply_platt(p_dom_te, cal_dom)

    # Fit Track A Logistic Log-Odds Stacking Meta-Learner on calibrated val logits
    X_web_meta_va = np.column_stack([prob_to_logit(p_url_web_va_c), prob_to_logit(p_cb_va_c), prob_to_logit(p_dom_va_c)])
    X_web_meta_te = np.column_stack([prob_to_logit(p_url_web_te_c), prob_to_logit(p_cb_te_c), prob_to_logit(p_dom_te_c)])
    meta_web = LogisticRegression(random_state=42)
    meta_web.fit(X_web_meta_va, y_web_va)
    p_web_fuse_va = meta_web.predict_proba(X_web_meta_va)[:, 1]
    p_web_fuse_te = meta_web.predict_proba(X_web_meta_te)[:, 1]
    thr_web_fuse = find_best_f1_threshold(p_web_fuse_va, y_web_va)

    p_web_avg_te = (p_url_web_te_c + p_cb_te_c + p_dom_te_c) / 3.0

    # ------------------------------------------------------------------
    # 3. TRACK B: HF VISION PAIRED FUSION (URL + CONVNEXT-TINY)
    # ------------------------------------------------------------------
    print("[3/4] Scoring HF Vision paired splits (ConvNeXt-Tiny + URLBERT-tiny)...")
    vis_val = pd.read_csv("datasets/processed/vision/val.csv")
    vis_test = pd.read_csv("datasets/processed/vision/test.csv")
    y_vis_va = vis_val["label"].to_numpy(np.int32)
    y_vis_te = vis_test["label"].to_numpy(np.int32)
    hard_types = {"login", "signup", "checkout", "dashboard"}
    hn_vis_te_all = ((vis_test["label"] == 0) & (vis_test["page_type_clean"].isin(hard_types))).to_numpy()

    p_vis_va = predict_vision(Path("models/vision/convnext_tiny/best.pt"), vis_val, device)
    p_vis_te = predict_vision(Path("models/vision/convnext_tiny/best.pt"), vis_test, device)
    cal_vision = fit_platt(p_vis_va, y_vis_va)
    p_vis_va_c, p_vis_te_c = apply_platt(p_vis_va, cal_vision), apply_platt(p_vis_te, cal_vision)
    thr_vis_cal = find_best_f1_threshold(p_vis_va_c, y_vis_va)

    # Paired URL + Screenshot subset (rows with non-null URL)
    va_pair_mask = vis_val["url"].notna().to_numpy()
    te_pair_mask = vis_test["url"].notna().to_numpy()
    y_vp_va = y_vis_va[va_pair_mask]
    y_vp_te = y_vis_te[te_pair_mask]
    hn_vp_te = hn_vis_te_all[te_pair_mask]

    p_url_vis_va = predict_hf("models/url/urlbert_tiny_finetuned", vis_val.loc[va_pair_mask, "url"].astype(str).tolist(), device, max_len=128, batch_size=64, desc="URL Vision Val")
    p_url_vis_te = predict_hf("models/url/urlbert_tiny_finetuned", vis_test.loc[te_pair_mask, "url"].astype(str).tolist(), device, max_len=128, batch_size=64, desc="URL Vision Test")
    p_url_vis_va_c = apply_platt(p_url_vis_va, cal_url)
    p_url_vis_te_c = apply_platt(p_url_vis_te, cal_url)

    X_vp_meta_va = np.column_stack([prob_to_logit(p_url_vis_va_c), prob_to_logit(p_vis_va_c[va_pair_mask])])
    X_vp_meta_te = np.column_stack([prob_to_logit(p_url_vis_te_c), prob_to_logit(p_vis_te_c[te_pair_mask])])
    meta_vis = LogisticRegression(random_state=42)
    meta_vis.fit(X_vp_meta_va, y_vp_va)
    p_vp_fuse_va = meta_vis.predict_proba(X_vp_meta_va)[:, 1]
    p_vp_fuse_te = meta_vis.predict_proba(X_vp_meta_te)[:, 1]
    thr_vp_fuse = find_best_f1_threshold(p_vp_fuse_va, y_vp_va)

    # ------------------------------------------------------------------
    # 4. PRINT CALIBRATION & ABLATION TABLES + SAVE FUSION ARTIFACTS
    # ------------------------------------------------------------------
    print("\n[4/4] Compiling Calibration & Multimodal Fusion Ablation Benchmarks...")

    cal_summary = {
        "text_distilbert": {
            "platt": cal_text,
            "raw_test": eval_metrics(y_txt_te, p_txt_te, 0.5),
            "calibrated_test": eval_metrics(y_txt_te, p_txt_te_cal, 0.5),
        },
        "url_urlbert_on_phish360": {
            "platt": cal_url,
            "raw_test": eval_metrics(y_web_te, p_url_web_te, 0.5),
            "calibrated_test": eval_metrics(y_web_te, p_url_web_te_c, 0.5),
        },
        "html_codebert": {
            "platt": cal_codebert,
            "raw_test": eval_metrics(y_web_te, p_cb_te, 0.5),
            "calibrated_test": eval_metrics(y_web_te, p_cb_te_c, 0.5),
        },
        "html_dom_lgbm": {
            "platt": cal_dom,
            "raw_test": eval_metrics(y_web_te, p_dom_te, 0.5),
            "calibrated_test": eval_metrics(y_web_te, p_dom_te_c, 0.5),
        },
        "vision_convnext_tiny": {
            "platt": cal_vision,
            "raw_test": eval_metrics(y_vis_te, p_vis_te, 0.5, hn_vis_te_all),
            "calibrated_test_050": eval_metrics(y_vis_te, p_vis_te_c, 0.5, hn_vis_te_all),
            "calibrated_test_val_thr": eval_metrics(y_vis_te, p_vis_te_c, thr_vis_cal, hn_vis_te_all),
        },
    }

    print("\n=== PER-BRAIN CALIBRATION IMPACT (HELD-OUT TEST: RAW -> PLATT CALIBRATED) ===")
    print(f"{'Brain':26s} | {'Platt (a, b)':18s} | {'Raw Brier':9s} | {'Cal Brier':9s} | {'Raw ECE':8s} | {'Cal ECE':8s}")
    print("-" * 92)
    for bname, info in cal_summary.items():
        r_m = info["raw_test"]
        c_m = info.get("calibrated_test", info.get("calibrated_test_050"))
        ab = f"({info['platt']['a']:.2f}, {info['platt']['b']:+.2f})"
        print(f"{bname:26s} | {ab:18s} | {r_m['brier']:9.5f} | {c_m['brier']:9.5f} | {r_m['ece']:8.5f} | {c_m['ece']:8.5f}")

    track_a_rows = [
        ("URLBERT-tiny (calibrated)", eval_metrics(y_web_te, p_url_web_te_c, 0.5)),
        ("LightGBM-DOM (calibrated)", eval_metrics(y_web_te, p_dom_te_c, 0.5)),
        ("CodeBERT-HTML (calibrated)", eval_metrics(y_web_te, p_cb_te_c, 0.5)),
        ("Equal Avg (URL+CB+DOM)", eval_metrics(y_web_te, p_web_avg_te, 0.5)),
        ("Fused Meta (URL+CB+DOM @0.5)", eval_metrics(y_web_te, p_web_fuse_te, 0.5)),
        ("Fused Meta (URL+CB+DOM @val)", eval_metrics(y_web_te, p_web_fuse_te, thr_web_fuse)),
    ]
    print_table(f"TRACK A: PHISH360 PAIRED WEB FUSION ABLATION (n={len(y_web_te)}, domain-disjoint)", track_a_rows, show_hn=False)
    web_w = [round(float(x), 4) for x in meta_web.coef_[0]]
    print(f"  Learned Track A Log-Odds Weights -> URL={web_w[0]} | CodeBERT={web_w[1]} | DOM-LGBM={web_w[2]} | intercept={float(meta_web.intercept_[0]):+.4f}")

    track_b_rows = [
        ("URLBERT-tiny (paired subset)", eval_metrics(y_vp_te, p_url_vis_te_c, 0.5, hn_vp_te)),
        ("ConvNeXt-Tiny (raw @0.5)", eval_metrics(y_vp_te, p_vis_te[te_pair_mask], 0.5, hn_vp_te)),
        ("ConvNeXt-Tiny (cal @val)", eval_metrics(y_vp_te, p_vis_te_c[te_pair_mask], thr_vis_cal, hn_vp_te)),
        ("Fused Meta (URL+Vision @0.5)", eval_metrics(y_vp_te, p_vp_fuse_te, 0.5, hn_vp_te)),
        ("Fused Meta (URL+Vision @val)", eval_metrics(y_vp_te, p_vp_fuse_te, thr_vp_fuse, hn_vp_te)),
    ]
    print_table(f"TRACK B: HF VISION PAIRED FUSION ABLATION (n={len(y_vp_te)}, brand-disjoint)", track_b_rows, show_hn=True)
    vis_w = [round(float(x), 4) for x in meta_vis.coef_[0]]
    print(f"  Learned Track B Log-Odds Weights -> URL={vis_w[0]} | ConvNeXt-Tiny={vis_w[1]} | intercept={float(meta_vis.intercept_[0]):+.4f}")

    # Save production fusion config + meta-learners
    joblib.dump(meta_web, "models/fusion/meta_web_url_html.pkl")
    joblib.dump(meta_vis, "models/fusion/meta_url_vision.pkl")

    fusion_config = {
        "checkpoints": {
            "text": "models/text/distilbert_general_finetuned",
            "url": "models/url/urlbert_tiny_finetuned",
            "html_neural": "models/html/codebert_finetuned",
            "html_dom": "models/html/lightgbm_html_baseline.pkl",
            "vision": "models/vision/convnext_tiny/best.pt",
        },
        "platt_calibrators": {
            "text": cal_text,
            "url": cal_url,
            "html_neural": cal_codebert,
            "html_dom": cal_dom,
            "vision": cal_vision,
        },
        "track_a_web_meta": {
            "features": ["url", "html_neural", "html_dom"],
            "weights": web_w,
            "intercept": round(float(meta_web.intercept_[0]), 4),
            "val_optimal_threshold": thr_web_fuse,
        },
        "track_b_vision_meta": {
            "features": ["url", "vision"],
            "weights": vis_w,
            "intercept": round(float(meta_vis.intercept_[0]), 4),
            "val_optimal_threshold": thr_vp_fuse,
        },
        "vision_standalone_val_threshold": thr_vis_cal,
    }
    FUSION_CONFIG_PATH.write_text(json.dumps(fusion_config, indent=2), encoding="utf-8")

    report = {
        "device": torch.cuda.get_device_name(0),
        "elapsed_seconds": round(time.perf_counter() - t_all, 1),
        "per_brain_calibration": cal_summary,
        "track_a_web_ablation": {name: m for name, m in track_a_rows},
        "track_a_weights": fusion_config["track_a_web_meta"],
        "track_b_vision_ablation": {name: m for name, m in track_b_rows},
        "track_b_weights": fusion_config["track_b_vision_meta"],
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved fusion config to {FUSION_CONFIG_PATH} and benchmark report to {REPORT_PATH} ({report['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()

