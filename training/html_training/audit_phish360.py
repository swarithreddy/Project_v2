"""Milestone 3B: Download and forensically audit the Phish360 paired web Parquet dataset."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import gdown
import pandas as pd
import pyarrow.parquet as pq
import tldextract
from PIL import Image

FOLDER_ID = "1ulQYtb63pZlhgcKMuTeiDze1onsY1yKT"
FOLDER_URL = f"https://drive.google.com/drive/folders/{FOLDER_ID}"
RAW_DIR = Path("datasets/raw/web/phish360")
REPORT_PATH = Path("evaluation/reports/m3_phish360_audit.json")
RAW_DIR.mkdir(parents=True, exist_ok=True)

EXTRACTOR = tldextract.TLDExtract(cache_dir="datasets/raw/url/.tld_cache")


def ensure_downloaded() -> list[Path]:
    parquets = sorted(RAW_DIR.rglob("*.parquet"))
    if parquets:
        print(f"Found {len(parquets)} existing Parquet file(s) in {RAW_DIR}")
        return parquets

    print(f"Downloading Phish360 folder from {FOLDER_URL} -> {RAW_DIR} ...")
    try:
        gdown.download_folder(id=FOLDER_ID, output=str(RAW_DIR), quiet=False, use_cookies=False)
    except Exception as exc:
        print(f"\nAutomated Drive download failed: {exc}")
        print(f"Manual fallback: open {FOLDER_URL}, download the Parquet files into {RAW_DIR.resolve()}, and re-run this script.")
        raise SystemExit(1)

    parquets = sorted(RAW_DIR.rglob("*.parquet"))
    if not parquets:
        all_files = [str(p.relative_to(RAW_DIR)) for p in RAW_DIR.rglob("*") if p.is_file()]
        print(f"Downloaded files (non-parquet): {all_files[:20]}")
        raise RuntimeError(f"No .parquet files found inside {RAW_DIR}")
    return parquets


def get_etld1(url: str) -> str:
    ext = EXTRACTOR(str(url))
    if ext.domain and ext.suffix:
        return f"{ext.domain}.{ext.suffix}".lower()
    return (ext.domain or urlsplit(str(url)).netloc or "unknown").lower()


def inspect_image_cell(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "null"
    raw_bytes = None
    if isinstance(val, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(val)
    elif isinstance(val, dict) and isinstance(val.get("bytes"), (bytes, bytearray)):
        raw_bytes = bytes(val["bytes"])
    if raw_bytes:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                return f"valid_image:{im.format}:{im.size[0]}x{im.size[1]}:{im.mode}"
        except Exception as exc:
            return f"invalid_image_bytes:{str(exc)[:60]}"
    return f"type={type(val).__name__}, preview={str(val)[:80]}"


def main() -> None:
    parquets = ensure_downloaded()

    print("\n=== 1. PARQUET FILE INVENTORY & SCHEMA ===")
    file_summaries = []
    dfs = []
    for p in parquets:
        pf = pq.ParquetFile(p)
        meta = pf.metadata
        mb = round(p.stat().st_size / (1024**2), 2)
        cols = [pf.schema_arrow.field(i).name for i in range(len(pf.schema_arrow))]
        dtypes = {pf.schema_arrow.field(i).name: str(pf.schema_arrow.field(i).type) for i in range(len(pf.schema_arrow))}
        print(f"  {p.name:40s} | rows={meta.num_rows:6d} | {mb:7.2f} MB | cols={cols}")
        file_summaries.append({"file": p.name, "rows": int(meta.num_rows), "mb": mb, "schema": dtypes})
        dfs.append(pd.read_parquet(p))

    df = pd.concat(dfs, ignore_index=True)
    print(f"\nCombined Phish360 shape: {df.shape}")
    print("Columns:", list(df.columns))

    null_counts = {c: int(df[c].isna().sum()) for c in df.columns}
    print("Null counts:", null_counts)

    # Auto-detect key modality columns
    lower_map = {c.lower(): c for c in df.columns}
    url_col = next((c for k, c in lower_map.items() if "url" in k), None)
    label_col = next((c for k, c in lower_map.items() if k in ("label", "class", "target", "is_phishing", "status", "type")), None)
    html_col = next((c for k, c in lower_map.items() if "html" in k or "dom" in k), None)
    img_col = next((c for k, c in lower_map.items() if any(w in k for w in ("image", "img", "screen", "shot", "png"))), None)

    print(f"\nDetected columns -> url={url_col} | label={label_col} | html={html_col} | image={img_col}")

    label_counts = {}
    sample_urls_by_label: dict[str, list[str]] = {}
    if label_col:
        label_counts = {str(k): int(v) for k, v in df[label_col].value_counts(dropna=False).items()}
        print(f"\n=== 2. LABEL DISTRIBUTION & SAMPLE URLS (POLARITY CHECK) ===")
        print("Raw label counts:", label_counts)
        if url_col:
            for lbl in df[label_col].dropna().unique():
                samples = df.loc[df[label_col] == lbl, url_col].dropna().astype(str).head(5).tolist()
                sample_urls_by_label[str(lbl)] = samples
                print(f"\n[Raw label == {lbl}] sample URLs:")
                for s in samples:
                    print(f"  - {s[:120]}")

    domain_stats = {}
    if url_col:
        clean_urls = df[url_col].fillna("").astype(str).str.strip()
        etlds = clean_urls.map(get_etld1)
        domain_stats = {
            "non_empty_urls": int((clean_urls.str.len() > 0).sum()),
            "exact_duplicate_urls": int(clean_urls.duplicated().sum()),
            "unique_etld1_domains": int(etlds.nunique()),
            "mixed_label_domains": int((df.assign(_d=etlds).groupby("_d")[label_col].nunique() > 1).sum()) if label_col else None,
        }
        print("\n=== 3. URL & DOMAIN LEAKAGE AUDIT ===")
        for k, v in domain_stats.items():
            print(f"  {k:25s}: {v}")

    html_stats = {}
    if html_col:
        h_series = df[html_col].dropna().map(lambda x: x.decode("utf-8", errors="replace") if isinstance(x, (bytes, bytearray)) else str(x))
        h_lens = h_series.str.len()
        html_stats = {
            "non_null_html": int(len(h_series)),
            "non_empty_html_gt50": int((h_lens > 50).sum()),
            "median_html_chars": float(h_lens.median()) if len(h_lens) else 0.0,
            "has_form_tag_rate": round(float(h_series.str.contains("<form", case=False, regex=False).mean()), 4) if len(h_series) else 0.0,
        }
        print("\n=== 4. RAW HTML AUDIT ===")
        for k, v in html_stats.items():
            print(f"  {k:25s}: {v}")

    img_samples = []
    if img_col:
        non_null_imgs = df[img_col].dropna().head(5).tolist()
        img_samples = [inspect_image_cell(x) for x in non_null_imgs]
        print("\n=== 5. SCREENSHOT COLUMN AUDIT (FIRST 5 NON-NULL) ===")
        for s in img_samples:
            print(f"  - {s}")

    summary = {
        "files": file_summaries,
        "total_rows": int(len(df)),
        "columns": list(df.columns),
        "null_counts": null_counts,
        "detected_columns": {"url": url_col, "label": label_col, "html": html_col, "image": img_col},
        "raw_label_counts": label_counts,
        "sample_urls_by_label": sample_urls_by_label,
        "domain_stats": domain_stats,
        "html_stats": html_stats,
        "image_sample_checks": img_samples,
    }
    REPORT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Phish360 audit report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
