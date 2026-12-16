"""Milestone 1B-1: Deduplicate PhiUSIIL, normalize polarity (1=phishing), and build eTLD+1 domain-disjoint splits."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import tldextract
from sklearn.model_selection import StratifiedGroupKFold

RAW_CSV = Path("datasets/raw/url/PhiUSIIL_Phishing_URL_Dataset.csv")
OUT_DIR = Path("datasets/processed/url")
REPORT_PATH = Path("evaluation/reports/m1_url_split_summary.json")
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXTRACTOR = tldextract.TLDExtract(cache_dir="datasets/raw/url/.tld_cache")


def get_etld1(url: str) -> str:
    ext = EXTRACTOR(url)
    if ext.domain and ext.suffix:
        return f"{ext.domain}.{ext.suffix}".lower()
    return (ext.domain or urlsplit(url).netloc or "unknown").lower()


def is_bare_homepage(url: str) -> int:
    parts = urlsplit(url)
    return int(parts.path in ("", "/") and not parts.query)


def main() -> None:
    df = pd.read_csv(RAW_CSV, usecols=["URL", "label"])
    orig_rows = len(df)

    df["url"] = df["URL"].astype(str).str.strip()
    df["raw_label"] = df["label"].astype(int)
    # PhiUSIIL encodes 0=phishing, 1=legitimate -> normalize to canonical 1=phishing, 0=legitimate
    df["label"] = (1 - df["raw_label"]).astype(int)

    # Hard polarity verification on known audited records
    uni_rows = df.loc[df["url"].str.contains("uni-mainz.de", case=False, na=False), "label"]
    assert len(uni_rows) > 0 and int(uni_rows.iloc[0]) == 0, "Polarity check failed: uni-mainz.de must be 0 (legitimate)."

    df = df.drop_duplicates(subset=["url"], keep="first").reset_index(drop=True)
    df["etld1"] = df["url"].map(get_etld1)
    df["is_homepage"] = df["url"].map(is_bare_homepage)
    df["is_https"] = df["url"].str.lower().str.startswith("https://").astype(int)

    # Check HTTPS distribution bias by canonical label
    https_by_label = {
        str(lbl): round(float(grp["is_https"].mean()), 4)
        for lbl, grp in df.groupby("label")
    }

    # Leakage-resistant eTLD+1 domain-disjoint split: ~70% train / ~15% val / ~15% test
    # Use 20-fold StratifiedGroupKFold (each fold = 5% of groups): 14 folds train, 3 folds val, 3 folds test
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)
    fold_ids = np.zeros(len(df), dtype=int)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, df["label"], df["etld1"])):
        fold_ids[val_idx] = fold_idx

    train_df = df.loc[fold_ids < 14, ["url", "etld1", "label", "is_homepage"]].reset_index(drop=True)
    val_df = df.loc[(fold_ids >= 14) & (fold_ids < 17), ["url", "etld1", "label", "is_homepage"]].reset_index(drop=True)
    test_df = df.loc[fold_ids >= 17, ["url", "etld1", "label", "is_homepage"]].reset_index(drop=True)

    # Strict zero-overlap domain assertions
    tr_doms, va_doms, te_doms = set(train_df["etld1"]), set(val_df["etld1"]), set(test_df["etld1"])
    assert len(tr_doms & va_doms) == 0, "Domain leakage between train and val!"
    assert len(tr_doms & te_doms) == 0, "Domain leakage between train and test!"
    assert len(va_doms & te_doms) == 0, "Domain leakage between val and test!"

    train_df.to_csv(OUT_DIR / "train.csv", index=False)
    val_df.to_csv(OUT_DIR / "val.csv", index=False)
    test_df.to_csv(OUT_DIR / "test.csv", index=False)

    summary = {
        "source": "PhiUSIIL (UCI, CC BY 4.0)",
        "original_rows": orig_rows,
        "deduplicated_rows": int(len(df)),
        "removed_duplicates": int(orig_rows - len(df)),
        "label_convention": "1=phishing, 0=legitimate",
        "https_rate_by_canonical_label": https_by_label,
        "domain_overlap_train_val": 0,
        "domain_overlap_train_test": 0,
        "domain_overlap_val_test": 0,
        "splits": {
            name: {
                "rows": int(len(part)),
                "pct": round(len(part) / len(df) * 100, 2),
                "unique_etld1": int(part["etld1"].nunique()),
                "phish_rate": round(float(part["label"].mean()), 4),
                "homepage_phish_count": int(((part["label"] == 1) & (part["is_homepage"] == 1)).sum()),
                "homepage_legit_count": int(((part["label"] == 0) & (part["is_homepage"] == 1)).sum()),
            }
            for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]
        },
    }
    REPORT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== MILESTONE 1B: DOMAIN-DISJOINT URL SPLITS READY ===")
    print(f"Deduplicated: {orig_rows} -> {len(df)} rows | HTTPS rate (0=legit, 1=phish): {https_by_label}")
    for name, s in summary["splits"].items():
        print(f"  {name:5s}: n={s['rows']:6d} ({s['pct']:5.2f}%) | domains={s['unique_etld1']:6d} | phish_rate={s['phish_rate']:.4f}")
    print(f"Saved splits to {OUT_DIR} and summary to {REPORT_PATH}")


if __name__ == "__main__":
    main()
