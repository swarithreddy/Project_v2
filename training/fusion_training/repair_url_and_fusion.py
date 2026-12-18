"""Repair Brain 2 (path-balanced URL model) and refit calibrated low-FPR Multimodal Fusion."""

from __future__ import annotations

import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from scipy.optimize import minimize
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
from sklearn.pipeline import Pipeline
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from shared.preflight import run_preflight
from inference.phishguard_engine import prepare_html_for_codebert
from shared.preprocessing.html_features import extract_html_matrix

URL_MODEL_PATH = Path("models/url/url_balanced_pipeline.pkl")
FUSION_CONFIG_PATH = Path("models/fusion/phishguard_fusion_config.json")
REPORT_PATH = Path("evaluation/reports/m5_repaired_url_and_fusion_benchmark.json")
VISION_CACHE_DIR = Path("datasets/processed/vision/cache_256")


def normalize_url(raw: str) -> str:
    s = str(raw or "").strip()
    if not s:
        return ""
    if "://" not in s:
        s = "https://" + s
    p = urlparse(s)
    scheme = p.scheme.lower()
    host = (p.hostname or "").lower()
    port = f":{p.port}" if p.port and p.port not in (80, 443) else ""
    path = p.path or ""
    if path == "/":
        path = ""
    query = f"?{p.query}" if p.query else ""
    return f"{scheme}://{host}{port}{path}{query}"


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
    z = prob_to_logit(probs_val)
    y = y_val.astype(np.float64)

    def nll(params: np.ndarray) -> float:
        a, b = params[0], params[1]
        pred = sigmoid(a * z + b)
        eps = 1e-12
        return float(-np.mean(y * np.log(pred + eps) + (1.0 - y) * np.log(1.0 - pred + eps)) + l2_reg * ((a - 1.0) ** 2 + b**2))

    res = minimize(nll, x0=np.array([1.0, 0.0]), method="BFGS")
    return {"a": round(float(max(res.x[0], 0.05)), 6), "b": round(float(res.x[1]), 6)}


def apply_platt(probs: np.ndarray, cal: dict[str, float]) -> np.ndarray:
    return sigmoid(cal["a"] * prob_to_logit(probs) + cal["b"])


def find_low_fpr_threshold(probs_val: np.ndarray, y_val: np.ndarray, max_fpr: float = 0.015) -> float:
    """Choose the lowest threshold that keeps validation FPR <= max_fpr."""
    neg = probs_val[y_val == 0]
    for t in np.linspace(0.35, 0.92, 58):
        if float((neg >= t).mean()) <= max_fpr:
            return round(float(t), 3)
    return 0.85


def eval_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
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
    }


@torch.no_grad()
def predict_hf(model_dir: str, texts: list[str], device: torch.device, max_len: int = 256, batch_size: int = 32, desc: str = "HF") -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(model_dir)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    pos_limit = getattr(mdl.config, "max_position_embeddings", max_len)
    if getattr(mdl.config, "model_type", "") in ("roberta", "camembert", "xlm-roberta"):
        pos_limit -= 2
    eff_len = min(max_len, pos_limit)
    out = np.empty(len(texts), dtype=np.float32)
    for start in tqdm(range(0, len(texts), batch_size), desc=desc, leave=False):
        batch = texts[start : start + batch_size]
        enc = tok(batch, padding=True, truncation=True, max_length=eff_len, return_tensors="pt")
        enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        with torch.amp.autocast("cuda", enabled=True):
            logits = mdl(**enc).logits.float()
        p = torch.sigmoid(logits.squeeze(-1)).cpu().numpy() if logits.shape[-1] == 1 else torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        out[start : start + len(batch)] = p
    del mdl, tok
    gc.collect()
    torch.cuda.empty_cache()
    return out


class _ImgDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_size: int) -> None:
        self.paths = []
        for fname, lp in zip(df["file_name"], df["local_path"]):
            cp = VISION_CACHE_DIR / f"{hashlib.md5(str(fname).encode('utf-8')).hexdigest()}.jpg"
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
    mdl = timm.create_model(ckpt["arch"], pretrained=False, num_classes=1)
    mdl.load_state_dict(ckpt["state_dict"])
    mdl = mdl.to(device).eval()
    loader = DataLoader(_ImgDataset(df, int(ckpt.get("img_size", 224))), batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
    probs = []
    for x in loader:
        with torch.amp.autocast("cuda", enabled=True):
            probs.append(torch.sigmoid(mdl(x.to(device, non_blocking=True)).squeeze(-1).float()).cpu().numpy())
    del mdl
    gc.collect()
    torch.cuda.empty_cache()
    return np.concatenate(probs)


def train_balanced_url_model(web_tr: pd.DataFrame, blocked_hosts: set[str]) -> Pipeline:
    """Train a path-balanced char-ngram URL classifier with zero domain leakage into val/test."""
    url_tr = pd.read_csv("datasets/processed/url/train.csv")
    url_tr["norm_url"] = url_tr["url"].astype(str).map(normalize_url)
    url_tr["host"] = url_tr["norm_url"].map(lambda u: (urlparse(u).hostname or "").lower())
    url_tr = url_tr[~url_tr["host"].isin(blocked_hosts)].copy()

    # Strictly balance (label x is_homepage) so paths/slashes cannot act as a phishing shortcut
    parts = []
    for hp in (0, 1):
        sub0 = url_tr[(url_tr["label"] == 0) & (url_tr["is_homepage"] == hp)]
        sub1 = url_tr[(url_tr["label"] == 1) & (url_tr["is_homepage"] == hp)]
        k = min(len(sub0), len(sub1), 15000)
        if k > 0:
            parts.append(sub0.sample(n=k, random_state=42)[["norm_url", "label"]])
            parts.append(sub1.sample(n=k, random_state=42)[["norm_url", "label"]])

    # Add Phish360 training URLs (real full URLs with paths for both classes)
    web_part = pd.DataFrame({
        "norm_url": web_tr["url"].astype(str).map(normalize_url),
        "label": web_tr["label"].to_numpy(np.int32),
    })
    parts.append(web_part)

    train_df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["norm_url"])
    print(
        f"Training balanced URL model on n={len(train_df)} unique normalized URLs "
        f"(phish_rate={train_df['label'].mean():.3f})..."
    )

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=80000, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    pipe.fit(train_df["norm_url"].tolist(), train_df["label"].to_numpy(np.int32))
    joblib.dump(pipe, URL_MODEL_PATH)
    return pipe


def main() -> None:
    req = [
        "datasets/processed/url/train.csv",
        "datasets/processed/web/train.parquet",
        "datasets/processed/web/val.parquet",
        "datasets/processed/web/test.parquet",
        "datasets/processed/vision/val.csv",
        "datasets/processed/vision/test.csv",
        "models/html/codebert_finetuned",
        "models/html/lightgbm_html_baseline.pkl",
        "models/vision/convnext_tiny/best.pt",
        "models/fusion/phishguard_fusion_config.json",
    ]
    device = run_preflight(require_cuda=True, min_free_disk_gb=2.0, min_free_vram_mb=1800.0, required_paths=req)
    t0 = time.perf_counter()

    web_tr = pd.read_parquet("datasets/processed/web/train.parquet", columns=["url", "label"])
    web_va = pd.read_parquet("datasets/processed/web/val.parquet", columns=["url", "label", "full_html"])
    web_te = pd.read_parquet("datasets/processed/web/test.parquet", columns=["url", "label", "full_html"])
    vis_va = pd.read_csv("datasets/processed/vision/val.csv")
    vis_te = pd.read_csv("datasets/processed/vision/test.csv")

    # Prevent any val/test domain from entering URL training
    blocked_hosts = set()
    for df in (web_va, web_te, vis_va, vis_te):
        for u in df["url"].dropna().astype(str):
            h = (urlparse(normalize_url(u)).hostname or "").lower()
            if h:
                blocked_hosts.add(h)

    print("[1/3] Training path-balanced Brain 2 (URL) model...")
    url_pipe = train_balanced_url_model(web_tr, blocked_hosts)

    probes = [
        "https://www.youtube.com/",
        "https://www.google.com/",
        "https://parent.neverskip.com/auth/login#/auth/login",
        "https://gurugramuniversity.ac.in/RE/Admin/login.php",
        "https://dhhodisha.in/index.php/admin",
        "http://secure-login-verify-bank.info/auth",
    ]
    print("\n--- Repaired URL Brain Probe Check ---")
    for u in probes:
        p = float(url_pipe.predict_proba([normalize_url(u)])[0, 1])
        print(f"  raw={p:.4f} | {u}")

    print("\n[2/3] Refitting Track A (Phish360 URL+HTML) & Track B (Vision URL+Image)...")
    y_web_va, y_web_te = web_va["label"].to_numpy(np.int32), web_te["label"].to_numpy(np.int32)
    p_url_va = url_pipe.predict_proba([normalize_url(u) for u in web_va["url"]])[:, 1]
    p_url_te = url_pipe.predict_proba([normalize_url(u) for u in web_te["url"]])[:, 1]

    pruned_va = [prepare_html_for_codebert(h) for h in tqdm(web_va["full_html"].astype(str), desc="Prune Val", leave=False)]
    pruned_te = [prepare_html_for_codebert(h) for h in tqdm(web_te["full_html"].astype(str), desc="Prune Test", leave=False)]
    p_cb_va = predict_hf("models/html/codebert_finetuned", pruned_va, device, max_len=256, batch_size=16, desc="CodeBERT Val")
    p_cb_te = predict_hf("models/html/codebert_finetuned", pruned_te, device, max_len=256, batch_size=16, desc="CodeBERT Test")

    lgbm_dom = joblib.load("models/html/lightgbm_html_baseline.pkl")
    p_dom_va = lgbm_dom.predict_proba(extract_html_matrix(web_va["full_html"].astype(str).tolist(), web_va["url"].astype(str).tolist()))[:, 1]
    p_dom_te = lgbm_dom.predict_proba(extract_html_matrix(web_te["full_html"].astype(str).tolist(), web_te["url"].astype(str).tolist()))[:, 1]

    cal_url = fit_platt(p_url_va, y_web_va)
    cal_cb = fit_platt(p_cb_va, y_web_va)
    cal_dom = fit_platt(p_dom_va, y_web_va)

    p_url_va_c, p_url_te_c = apply_platt(p_url_va, cal_url), apply_platt(p_url_te, cal_url)
    p_cb_va_c, p_cb_te_c = apply_platt(p_cb_va, cal_cb), apply_platt(p_cb_te, cal_cb)
    p_dom_va_c, p_dom_te_c = apply_platt(p_dom_va, cal_dom), apply_platt(p_dom_te, cal_dom)

    X_web_va = np.column_stack([prob_to_logit(p_url_va_c), prob_to_logit(p_cb_va_c), prob_to_logit(p_dom_va_c)])
    X_web_te = np.column_stack([prob_to_logit(p_url_te_c), prob_to_logit(p_cb_te_c), prob_to_logit(p_dom_te_c)])
    meta_web = LogisticRegression(random_state=42).fit(X_web_va, y_web_va)
    p_web_va = meta_web.predict_proba(X_web_va)[:, 1]
    p_web_te = meta_web.predict_proba(X_web_te)[:, 1]
    thr_web_low_fpr = find_low_fpr_threshold(p_web_va, y_web_va, max_fpr=0.015)

    # Track B: Vision + URL
    y_vis_va, y_vis_te = vis_va["label"].to_numpy(np.int32), vis_te["label"].to_numpy(np.int32)
    p_vis_va = predict_vision(Path("models/vision/convnext_tiny/best.pt"), vis_va, device)
    p_vis_te = predict_vision(Path("models/vision/convnext_tiny/best.pt"), vis_te, device)
    cal_vis = fit_platt(p_vis_va, y_vis_va)
    p_vis_va_c, p_vis_te_c = apply_platt(p_vis_va, cal_vis), apply_platt(p_vis_te, cal_vis)

    va_m, te_m = vis_va["url"].notna().to_numpy(), vis_te["url"].notna().to_numpy()
    p_uv_va_c = apply_platt(url_pipe.predict_proba([normalize_url(u) for u in vis_va.loc[va_m, "url"]])[:, 1], cal_url)
    p_uv_te_c = apply_platt(url_pipe.predict_proba([normalize_url(u) for u in vis_te.loc[te_m, "url"]])[:, 1], cal_url)

    X_vis_va = np.column_stack([prob_to_logit(p_uv_va_c), prob_to_logit(p_vis_va_c[va_m])])
    X_vis_te = np.column_stack([prob_to_logit(p_uv_te_c), prob_to_logit(p_vis_te_c[te_m])])
    meta_vis = LogisticRegression(random_state=42).fit(X_vis_va, y_vis_va[va_m])
    p_vf_va = meta_vis.predict_proba(X_vis_va)[:, 1]
    p_vf_te = meta_vis.predict_proba(X_vis_te)[:, 1]
    thr_vis_low_fpr = find_low_fpr_threshold(p_vf_va, y_vis_va[va_m], max_fpr=0.025)

    print("\n[3/3] Held-Out Test Benchmarks After Repair:")
    m_url = eval_metrics(y_web_te, p_url_te_c, 0.5)
    m_web_50 = eval_metrics(y_web_te, p_web_te, 0.5)
    m_web_low = eval_metrics(y_web_te, p_web_te, thr_web_low_fpr)
    m_vis_low = eval_metrics(y_vis_te[te_m], p_vf_te, thr_vis_low_fpr)

    print(f"  Repaired URL Brain (Phish360)   : F1={m_url['f1']:.4f} | ROC={m_url['roc_auc']:.4f} | FPR={m_url['fpr']:.4f} | ECE={m_url['ece']:.5f}")
    print(f"  Track A Fused (@0.50)           : F1={m_web_50['f1']:.4f} | ROC={m_web_50['roc_auc']:.4f} | FPR={m_web_50['fpr']:.4f} | ECE={m_web_50['ece']:.5f}")
    print(f"  Track A Fused (Low-FPR @{thr_web_low_fpr:.3f}) : F1={m_web_low['f1']:.4f} | Prec={m_web_low['precision']:.4f} | Rec={m_web_low['recall']:.4f} | FPR={m_web_low['fpr']:.4f}")
    print(f"  Track B Fused (Low-FPR @{thr_vis_low_fpr:.3f}) : F1={m_vis_low['f1']:.4f} | ROC={m_vis_low['roc_auc']:.4f} | FPR={m_vis_low['fpr']:.4f}")

    joblib.dump(meta_web, "models/fusion/meta_web_url_html.pkl")
    joblib.dump(meta_vis, "models/fusion/meta_url_vision.pkl")

    old_cfg = json.loads(FUSION_CONFIG_PATH.read_text(encoding="utf-8"))
    new_cfg = {
        "checkpoints": {
            "text": old_cfg["checkpoints"]["text"],
            "url": str(URL_MODEL_PATH),
            "url_backend": "sklearn_pipeline",
            "html_neural": old_cfg["checkpoints"]["html_neural"],
            "html_dom": old_cfg["checkpoints"]["html_dom"],
            "vision": old_cfg["checkpoints"]["vision"],
        },
        "platt_calibrators": {
            "text": old_cfg["platt_calibrators"]["text"],
            "url": cal_url,
            "html_neural": cal_cb,
            "html_dom": cal_dom,
            "vision": cal_vis,
        },
        "track_a_web_meta": {
            "features": ["url", "html_neural", "html_dom"],
            "weights": [round(float(x), 4) for x in meta_web.coef_[0]],
            "intercept": round(float(meta_web.intercept_[0]), 4),
            "val_optimal_threshold": thr_web_low_fpr,
        },
        "track_b_vision_meta": {
            "features": ["url", "vision"],
            "weights": [round(float(x), 4) for x in meta_vis.coef_[0]],
            "intercept": round(float(meta_vis.intercept_[0]), 4),
            "val_optimal_threshold": thr_vis_low_fpr,
        },
        "vision_standalone_val_threshold": 0.55,
    }
    FUSION_CONFIG_PATH.write_text(json.dumps(new_cfg, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(json.dumps({
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "repaired_url_phish360": m_url,
        "track_a_050": m_web_50,
        "track_a_low_fpr": m_web_low,
        "track_b_low_fpr": m_vis_low,
        "config": new_cfg,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved repaired URL model, fusion meta-learners, and config in {round(time.perf_counter() - t0, 1)}s.")


if __name__ == "__main__":
    main()

