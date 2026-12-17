"""Milestone 3C-1: Audit real full_html, deduplicate Phish360, and freeze eTLD+1 domain-disjoint Parquet splits."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import tldextract
from sklearn.model_selection import StratifiedGroupKFold

RAW_DIR = Path("datasets/raw/web/phish360")
OUT_DIR = Path("datasets/processed/web")
REPORT_PATH = Path("evaluation/reports/m3_web_split_summary.json")
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXTRACTOR = tldextract.TLDExtract(cache_dir="datasets/raw/url/.tld_cache")


def get_etld1(url: str) -> str:
    ext = EXTRACTOR(str(url))
    if ext.domain and ext.suffix:
        return f"{ext.domain}.{ext.suffix}".lower()
    return (ext.domain or urlsplit(str(url)).netloc or "unknown").lower()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def main() -> None:
    legit_df = pd.read_parquet(RAW_DIR / "Phish360_legit.parquet")
    phish_df = pd.read_parquet(RAW_DIR / "Phish360_phish.parquet")
    common_cols = [c for c in legit_df.columns if c in phish_df.columns]
    df = pd.concat([legit_df[common_cols], phish_df[common_cols]], ignore_index=True)
    orig_rows = len(df)

    df["url"] = df["URL"].fillna("").astype(str).str.strip()
    df["full_html"] = df["full_html"].fillna("").astype(str)
    df["label"] = (df["Class"].astype(str).str.lower() == "phish").astype(int)

    # Audit real full_html before deduplication
    html_lens = df["full_html"].str.len()
    has_form_rate = float(df["full_html"].str.contains("<form", case=False, regex=False).mean())
    has_pass_rate = float(df["full_html"].str.contains("password", case=False, regex=False).mean())
    empty_html = int((html_lens < 50).sum())

    print("=== REAL full_html AUDIT ===")
    print(f"  Total rows           : {orig_rows}")
    print(f"  Empty/tiny (<50 ch)  : {empty_html}")
    print(f"  Median HTML chars    : {float(html_lens.median()):.0f} | P90: {float(html_lens.quantile(0.9)):.0f}")
    print(f"  Contains <form>      : {has_form_rate:.4f}")
    print(f"  Contains 'password'  : {has_pass_rate:.4f}")

    # Drop empty HTML, deduplicate exact URL and exact HTML hash
    df = df.loc[html_lens >= 50].copy()
    df["html_hash"] = df["full_html"].map(sha256_text)
    df = df.drop_duplicates(subset=["url"], keep="first")
    df = df.drop_duplicates(subset=["html_hash"], keep="first").reset_index(drop=True)
    df["etld1"] = df["url"].map(get_etld1)

    # Hard polarity check
    assert int(df.loc[df["Class"].str.lower() == "phish", "label"].min()) == 1
    assert int(df.loc[df["Class"].str.lower() == "legit", "label"].max()) == 0

    # 20-fold StratifiedGroupKFold by eTLD+1 -> 14 train (70%), 3 val (15%), 3 test (15%)
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)
    fold_ids = np.zeros(len(df), dtype=int)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, df["label"], df["etld1"])):
        fold_ids[val_idx] = fold_idx

    keep_cols = ["folder_name", "url", "etld1", "label", "brand", "SSL", "image_path", "full_html"]
    train_df = df.loc[fold_ids < 14, keep_cols].reset_index(drop=True)
    val_df = df.loc[(fold_ids >= 14) & (fold_ids < 17), keep_cols].reset_index(drop=True)
    test_df = df.loc[fold_ids >= 17, keep_cols].reset_index(drop=True)

    # Strict zero-overlap domain assertions
    tr_d, va_d, te_d = set(train_df["etld1"]), set(val_df["etld1"]), set(test_df["etld1"])
    assert len(tr_d & va_d) == 0, "Domain leakage between train and val!"
    assert len(tr_d & te_d) == 0, "Domain leakage between train and test!"
    assert len(va_d & te_d) == 0, "Domain leakage between val and test!"

    train_df.to_parquet(OUT_DIR / "train.parquet", index=False)
    val_df.to_parquet(OUT_DIR / "val.parquet", index=False)
    test_df.to_parquet(OUT_DIR / "test.parquet", index=False)

    summary = {
        "source": "Phish360 (URL + full_html)",
        "original_rows": orig_rows,
        "empty_html_dropped": empty_html,
        "deduplicated_rows": int(len(df)),
        "median_html_chars": float(html_lens.median()),
        "has_form_rate": round(has_form_rate, 4),
        "has_password_rate": round(has_pass_rate, 4),
        "domain_overlap_train_val": 0,
        "domain_overlap_train_test": 0,
        "domain_overlap_val_test": 0,
        "splits": {
            name: {
                "rows": int(len(part)),
                "pct": round(len(part) / len(df) * 100, 2),
                "unique_etld1": int(part["etld1"].nunique()),
                "phish_rate": round(float(part["label"].mean()), 4),
            }
            for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]
        },
    }
    REPORT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== MILESTONE 3C: DOMAIN-DISJOINT WEB SPLITS READY ===")
    print(f"Deduplicated: {orig_rows} -> {len(df)} unique HTML pages")
    for name, s in summary["splits"].items():
        print(f"  {name:5s}: n={s['rows']:5d} ({s['pct']:5.2f}%) | domains={s['unique_etld1']:5d} | phish_rate={s['phish_rate']:.4f}")
    print(f"Saved Parquet splits to {OUT_DIR} and summary to {REPORT_PATH}")


if __name__ == "__main__":
    main()
