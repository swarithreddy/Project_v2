"""Milestone 1A: Download and forensically audit the raw UCI PhiUSIIL dataset."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import requests
import tldextract

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
RAW_DIR = Path("datasets/raw/url")
ZIP_PATH = RAW_DIR / "phiusiil.zip"
REPORT_PATH = Path("evaluation/reports/m1_phiusiil_audit.json")

EXTRACTOR = tldextract.TLDExtract(cache_dir=str(RAW_DIR / ".tld_cache"))


def download_phiusiil() -> Path:
    if not ZIP_PATH.exists():
        print(f"Downloading PhiUSIIL archive from {UCI_ZIP_URL} ...")
        with requests.get(UCI_ZIP_URL, stream=True, timeout=60, headers={"User-Agent": "PhishGuard-Audit/1.0"}) as r:
            r.raise_for_status()
            with open(ZIP_PATH, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
        print(f"Saved archive ({ZIP_PATH.stat().st_size / (1024**2):.2f} MB) to {ZIP_PATH}")
    else:
        print(f"Using cached archive at {ZIP_PATH}")

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        names = zf.namelist()
        print("Archive contents:", names)
        csv_names = [n for n in names if n.lower().endswith(".csv")]
        if not csv_names:
            raise RuntimeError(f"No CSV file found inside {ZIP_PATH}: {names}")
        target_csv = RAW_DIR / Path(csv_names[0]).name
        if not target_csv.exists():
            with zf.open(csv_names[0]) as src, open(target_csv, "wb") as dst:
                dst.write(src.read())
    return target_csv


def get_etld_plus_one(url: str) -> str:
    ext = EXTRACTOR(str(url))
    if ext.domain and ext.suffix:
        return f"{ext.domain}.{ext.suffix}".lower()
    return (ext.domain or urlsplit(str(url)).netloc or "unknown").lower()


def is_bare_homepage(url: str) -> bool:
    parts = urlsplit(str(url).strip())
    return parts.path in ("", "/") and not parts.query


def main() -> None:
    csv_path = download_phiusiil()
    df = pd.read_csv(csv_path)
    print(f"\nLoaded CSV: {csv_path} | Shape: {df.shape}")
    print("Columns:", list(df.columns))

    url_col = next((c for c in df.columns if c.lower() == "url"), None)
    label_col = next((c for c in df.columns if c.lower() == "label"), None)
    if not url_col or not label_col:
        raise RuntimeError(f"Expected URL and label columns, got: {list(df.columns)}")

    null_counts = {k: int(v) for k, v in df.isnull().sum().items() if v > 0}
    raw_label_counts = {str(k): int(v) for k, v in df[label_col].value_counts(dropna=False).items()}

    print("\n=== RAW LABEL DISTRIBUTION & SAMPLE URLS (POLARITY CHECK) ===")
    print("Raw label value counts:", raw_label_counts)
    for lbl in sorted(df[label_col].dropna().unique()):
        samples = df.loc[df[label_col] == lbl, url_col].dropna().head(5).tolist()
        print(f"\n[Raw label == {lbl}] sample URLs:")
        for s in samples:
            print(f"  {s}")

    # Deduplication & Domain Grouping Analysis
    df["_clean_url"] = df[url_col].astype(str).str.strip()
    exact_dup_urls = int(df.duplicated(subset=["_clean_url"]).sum())
    conflicting_urls = int(
        (df.groupby("_clean_url")[label_col].nunique() > 1).sum()
    )

    df["_etld1"] = df["_clean_url"].map(get_etld_plus_one)
    unique_domains = int(df["_etld1"].nunique())
    mixed_label_domains = int((df.groupby("_etld1")[label_col].nunique() > 1).sum())

    # Homepage vs. Deep-Path Shortcut Check
    df["_is_homepage"] = df["_clean_url"].map(is_bare_homepage)
    homepage_by_label = {
        str(lbl): round(float(grp["_is_homepage"].mean()), 4)
        for lbl, grp in df.groupby(label_col)
    }

    print("\n=== DUPLICATE, DOMAIN & PATH SHORTCUT AUDIT ===")
    print(f"  Total rows                  : {len(df)}")
    print(f"  Missing values per column   : {null_counts or 'None (0 nulls)'}")
    print(f"  Exact duplicate URLs        : {exact_dup_urls}")
    print(f"  Conflicting-label URLs      : {conflicting_urls}")
    print(f"  Unique eTLD+1 domains       : {unique_domains}")
    print(f"  Mixed-label eTLD+1 domains  : {mixed_label_domains}")
    print(f"  Bare-homepage rate by label : {homepage_by_label}")

    audit_summary = {
        "csv_file": str(csv_path),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "null_counts": null_counts,
        "raw_label_counts": raw_label_counts,
        "exact_duplicate_urls": exact_dup_urls,
        "conflicting_label_urls": conflicting_urls,
        "unique_etld1_domains": unique_domains,
        "mixed_label_etld1_domains": mixed_label_domains,
        "bare_homepage_rate_by_raw_label": homepage_by_label,
    }
    REPORT_PATH.write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")
    print(f"\nSaved PhiUSIIL audit report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
