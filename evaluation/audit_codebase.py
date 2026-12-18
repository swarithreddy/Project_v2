"""Read-only full codebase & false-positive root-cause audit for PhishGuard Hybrid AI."""

from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

print("=== 1. CODEBASE FILE INVENTORY ===")
for folder in ("shared", "inference", "api", "models/fusion"):
    p = Path(folder)
    if p.exists():
        files = sorted(str(f) for f in p.rglob("*") if f.is_file() and "__pycache__" not in str(f))
        print(f"[{folder}] ({len(files)} files):")
        for f in files:
            print(f"  - {f}")

print("\n=== 2. URL BRAIN ROOT-CAUSE AUDIT (URLBERT-tiny vs LightGBM-URL) ===")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained("models/url/urlbert_tiny_finetuned")
mdl = AutoModelForSequenceClassification.from_pretrained("models/url/urlbert_tiny_finetuned").to(device).eval()
max_len = min(64, getattr(mdl.config, "max_position_embeddings", 64))
print(f"URLBERT config: id2label={getattr(mdl.config, 'id2label', None)} | num_labels={mdl.config.num_labels} | max_pos={max_len}")

@torch.no_grad()
def score_urlbert(urls: list[str]) -> list[float]:
    enc = tok(urls, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    logits = mdl(**enc).logits.float()
    if logits.shape[-1] == 1:
        return [round(float(x), 4) for x in torch.sigmoid(logits.squeeze(-1)).cpu().numpy()]
    return [round(float(x), 4) for x in torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()]

probe_urls = [
    "https://www.youtube.com/",
    "www.youtube.com",
    "youtube.com",
    "https://www.google.com/",
    "google.com",
    "https://parent.neverskip.com/auth/login#/auth/login",
    "https://gurugramuniversity.ac.in/RE/Admin/login.php",
    "gurugramuniversity.ac.in/RE/Admin/login.php",
    "https://dhhodisha.in/index.php/admin",
    "http://secure-login-verify-bank.info/auth",
]
for u, p in zip(probe_urls, score_urlbert(probe_urls)):
    print(f"  URLBERT raw={p:.4f} | {u}")

# Check original URL dataset format if present
url_dir = Path("datasets/processed/url")
if url_dir.exists():
    for cand in sorted(url_dir.glob("*")):
        print(f"  Found URL split file: {cand.name}")
    for test_cand in ("test.csv", "test.parquet"):
        tp = url_dir / test_cand
        if tp.exists():
            udf = pd.read_csv(tp) if tp.suffix == ".csv" else pd.read_parquet(tp)
            ucol = next((c for c in udf.columns if "url" in c.lower()), udf.columns[0])
            lcol = next((c for c in udf.columns if "label" in c.lower()), None)
            print(f"  URL train/test sample format ({tp.name}, cols={list(udf.columns)}):")
            for lbl in ([0, 1] if lcol else [None]):
                sub = udf[udf[lcol] == lbl] if lbl is not None else udf
                samples = sub[ucol].astype(str).head(3).tolist()
                probs = score_urlbert(samples)
                print(f"    label={lbl}: {list(zip(samples, probs))}")
            break

lgbm_url_p = Path("models/url/lightgbm_url_baseline.pkl")
if lgbm_url_p.exists():
    lgbm_u = joblib.load(lgbm_url_p)
    print(f"  LightGBM-URL: type={type(lgbm_u).__name__} | n_features={getattr(lgbm_u, 'n_features_in_', None)} | names={getattr(lgbm_u, 'feature_name_', None)}")

print("\n=== 3. PHISH360 LOGIN-FORM CONFOUNDING AUDIT (Brain 4 HTML) ===")
web_tr = pd.read_parquet("datasets/processed/web/train.parquet", columns=["url", "label", "full_html"])
has_pw = web_tr["full_html"].astype(str).str.contains(r'type\s*=\s*["\']?password', case=False, regex=True)
has_form = web_tr["full_html"].astype(str).str.contains(r'<form\b', case=False, regex=True)
html_len = web_tr["full_html"].astype(str).str.len()
for lbl, name in [(0, "LEGITIMATE"), (1, "PHISHING")]:
    m = web_tr["label"] == lbl
    print(
        f"  {name:10s} (n={int(m.sum()):5d}): "
        f"has_password_input={has_pw[m].mean()*100:5.1f}% | "
        f"has_form={has_form[m].mean()*100:5.1f}% | "
        f"median_html_len={int(html_len[m].median()):6d} chars"
    )

print("\n=== 4. HTML FEATURE EXTRACTOR & PRUNER SIGNATURE ===")
hf_path = Path("shared/preprocessing/html_features.py")
if hf_path.exists():
    txt = hf_path.read_text(encoding="utf-8", errors="replace")
    print(f"  html_features.py lines={len(txt.splitlines())}")
    for line in txt.splitlines():
        if line.strip().startswith(("def ", "FEATURE_NAMES", "HTML_FEATURE")):
            print("   ", line)

uf_candidates = list(Path("shared").rglob("*url*"))
print("  URL preprocessing files:", [str(x) for x in uf_candidates])

print("\n=== 5. CURRENT ENGINE & DOMAIN INTEL STATUS ===")
eng_txt = Path("inference/phishguard_engine.py").read_text(encoding="utf-8", errors="replace")
print("  domain_intel.py exists:", Path("inference/domain_intel.py").exists())
print("  engine uses domain_intel:", "analyze_domain_signals" in eng_txt)
print("  engine uses _clean_html_for_codebert:", "_clean_html_for_codebert" in eng_txt)
print("  fusion config:", Path("models/fusion/phishguard_fusion_config.json").read_text(encoding="utf-8"))
