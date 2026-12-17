"""Milestone 4A-2: Read-only audit of Phishpedia Drive link context and Hugging Face screenshot repo structure."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import requests
from huggingface_hub import HfApi

REPORT_PATH = Path("evaluation/reports/m4_vision_candidates_audit.json")
HEADERS = {"User-Agent": "PhishGuard-Audit/1.0"}


def inspect_phishpedia_context() -> dict[str, Any]:
    url = "https://raw.githubusercontent.com/lindsey98/Phishpedia/main/README.md"
    r = requests.get(url, timeout=20, headers=HEADERS)
    r.raise_for_status()
    lines = r.text.splitlines()
    hits = []
    print("=== 1. PHISHPEDIA README CONTEXT (DRIVE / DATASET LINKS) ===")
    for idx, line in enumerate(lines):
        if any(k in line.lower() for k in ("drive.google", "dataset", "30k", "25k", "benign", "phish_sample", "screenshot")):
            snippet = " | ".join(l.strip() for l in lines[max(0, idx - 1) : min(len(lines), idx + 2)] if l.strip())
            if snippet not in hits:
                hits.append(snippet[:240])
                print(f"  - {snippet[:180]}")
    return {"readme_hits": hits[:15]}


def inspect_hf_screenshots() -> dict[str, Any]:
    api = HfApi()
    ds_id = "shresthsamyak/phishing-website-screenshots"
    print(f"\n=== 2. HUGGING FACE REPO TREE: {ds_id} ===")
    files = api.list_repo_files(repo_id=ds_id, repo_type="dataset")
    img_exts = (".png", ".jpg", ".jpeg", ".webp")
    img_files = [f for f in files if f.lower().endswith(img_exts)]
    other_files = [f for f in files if not f.lower().endswith(img_exts)]

    top_dirs = Counter(f.split("/")[0] for f in img_files if "/" in f)
    domains_by_class: dict[str, set[str]] = {}
    for f in img_files:
        parts = f.split("/")
        if len(parts) >= 3:
            domains_by_class.setdefault(parts[0], set()).add(parts[1])

    print(f"  Total repo files   : {len(files)}")
    print(f"  Total image files  : {len(img_files)}")
    print(f"  Images by class    : {dict(top_dirs)}")
    print(f"  Unique folders/dom : { {k: len(v) for k, v in domains_by_class.items()} }")
    print(f"  Non-image samples  : {other_files[:10]}")
    print(f"  Sample image paths : {img_files[:4]} ... {img_files[-4:]}")

    return {
        "repo_id": ds_id,
        "total_files": len(files),
        "total_images": len(img_files),
        "images_by_class": dict(top_dirs),
        "unique_domains_by_class": {k: len(v) for k, v in domains_by_class.items()},
        "non_image_samples": other_files[:15],
        "sample_paths_head": img_files[:5],
        "sample_paths_tail": img_files[-5:],
    }


def search_other_hf_vision() -> list[dict[str, Any]]:
    api = HfApi()
    print("\n=== 3. OTHER COMPACT HF SCREENSHOT / WEBPAGE DATASETS ===")
    seen, out = set(), []
    for q in ("phishing screenshot", "phishing website image", "phishpedia"):
        for ds in api.list_datasets(search=q, limit=6):
            if ds.id in seen:
                continue
            seen.add(ds.id)
            try:
                info = api.dataset_info(ds.id, files_metadata=True)
                mb = round(sum((s.size or 0) for s in (info.siblings or [])) / (1024**2), 1)
                row = {"id": ds.id, "downloads": info.downloads, "size_mb": mb}
                out.append(row)
                print(f"  - {ds.id:48s} | {mb:7.1f} MB | dl={info.downloads}")
            except Exception:
                pass
    return out


def main() -> None:
    payload = {
        "phishpedia": inspect_phishpedia_context(),
        "hf_primary": inspect_hf_screenshots(),
        "hf_other_matches": search_other_hf_vision(),
    }
    REPORT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Vision candidate audit to {REPORT_PATH}")


if __name__ == "__main__":
    main()
