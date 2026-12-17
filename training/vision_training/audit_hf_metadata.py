"""Milestone 4B-1: Fast local forensic audit of shresthsamyak/phishing-website-screenshots metadata.csv."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

META_CSV = Path("datasets/raw/vision/metadata.csv")
REPORT_PATH = Path("evaluation/reports/m4_hf_metadata_audit.json")


def main() -> None:
    assert META_CSV.exists(), f"Missing {META_CSV}. Run probe_vision_download first."
    df = pd.read_csv(META_CSV)

    # Extract folder-level group from file_name: <class>/<folder>/<page>.png
    parts = df["file_name"].astype(str).str.split("/", expand=True)
    df["folder_class"] = parts[0]
    df["folder_group"] = parts[1].fillna("unknown")
    df["res"] = df["image_width"].fillna(-1).astype(int).astype(str) + "x" + df["image_height"].fillna(-1).astype(int).astype(str)

    report: dict[str, Any] = {"total_rows": int(len(df)), "by_label": {}}
    print("=== MILESTONE 4B-1: HF SCREENSHOT METADATA FORENSIC AUDIT ===")
    print(f"Total rows: {len(df)} | Raw label counts: {df['label'].value_counts(dropna=False).to_dict()}")

    for lbl in sorted(df["label"].dropna().unique()):
        sub = df[df["label"] == lbl]
        n = len(sub)
        has_meta = int(sub["url"].notna().sum())
        blanks = int((sub["is_blank"] == True).sum())
        captchas = int((sub["is_captcha"] == True).sum())
        errors = int((sub["is_error_page"] == True).sum())
        clean = sub[(sub["is_blank"] != True) & (sub["is_captcha"] != True) & (sub["is_error_page"] != True)]
        dup_hashes = int(clean["image_hash"].dropna().duplicated().sum())
        est_mb = round(float(clean["file_size_bytes"].fillna(clean["file_size_bytes"].median()).sum()) / (1024**2), 1)
        top_res = clean["res"].value_counts().head(5).to_dict()
        top_pages = clean["page_type"].fillna("missing").value_counts().head(5).to_dict()

        info = {
            "total": int(n),
            "with_url_metadata": has_meta,
            "is_blank": blanks,
            "is_captcha": captchas,
            "is_error_page": errors,
            "clean_rows": int(len(clean)),
            "unique_folders": int(clean["folder_group"].nunique()),
            "duplicate_image_hashes": dup_hashes,
            "est_clean_size_mb": est_mb,
            "top_resolutions": top_res,
            "top_page_types": top_pages,
        }
        report["by_label"][str(int(lbl))] = info
        print(f"\n[Label == {int(lbl)} ({sub['label_name'].iloc[0]})]")
        print(f"  Total={n} | With URL={has_meta} | Blank={blanks} | Captcha={captchas} | Error={errors} | Clean={len(clean)}")
        print(f"  Unique folders={info['unique_folders']} | Dup image_hash={dup_hashes} | Est total size={est_mb} MB")
        print(f"  Top resolutions : {top_res}")
        print(f"  Top page_types  : {top_pages}")

    # Check cross-class folder/hash overlap
    legit_clean = df[(df["label"] == 0) & (df["is_blank"] != True) & (df["is_captcha"] != True) & (df["is_error_page"] != True)]
    phish_clean = df[(df["label"] == 1) & (df["is_blank"] != True) & (df["is_captcha"] != True) & (df["is_error_page"] != True)]
    cross_hash = len(set(legit_clean["image_hash"].dropna()) & set(phish_clean["image_hash"].dropna()))
    cross_folder = len(set(legit_clean["folder_group"]) & set(phish_clean["folder_group"]))
    report["cross_class_hash_overlap"] = cross_hash
    report["cross_class_folder_overlap"] = cross_folder

    # Estimate size for a 3:1 balanced subset (all clean phish + 3x clean legit)
    n_phish = len(phish_clean)
    n_legit_target = min(len(legit_clean), n_phish * 3)
    med_legit_bytes = float(legit_clean["file_size_bytes"].median()) if legit_clean["file_size_bytes"].notna().any() else 650_000.0
    med_phish_bytes = float(phish_clean["file_size_bytes"].median()) if phish_clean["file_size_bytes"].notna().any() else 650_000.0
    est_subset_mb = round((n_phish * med_phish_bytes + n_legit_target * med_legit_bytes) / (1024**2), 1)
    report["proposed_balanced_subset"] = {
        "phish_count": int(n_phish),
        "legit_count": int(n_legit_target),
        "total_images": int(n_phish + n_legit_target),
        "est_download_mb": est_subset_mb,
    }

    print("\n=== CROSS-CLASS & SUBSET ESTIMATE ===")
    print(f"  Cross-class image_hash overlap : {cross_hash}")
    print(f"  Cross-class folder overlap     : {cross_folder}")
    print(f"  Proposed 3:1 subset            : {n_phish} phish + {n_legit_target} legit = {n_phish + n_legit_target} images (~{est_subset_mb} MB)")

    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved metadata audit to {REPORT_PATH}")


if __name__ == "__main__":
    main()
