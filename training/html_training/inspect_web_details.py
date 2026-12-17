"""Milestone 3A-2: Read-only inspection of Phish360 README links, PhishIntention main branch, and HF dataset metadata."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import requests
from huggingface_hub import HfApi

REPORT_PATH = Path("evaluation/reports/m3_paired_web_details.json")
HEADERS = {"User-Agent": "PhishGuard-Audit/1.0"}


def inspect_phish360_readme() -> dict[str, Any]:
    url = "https://raw.githubusercontent.com/almakhamreh/Multimodal-Phishing-Benchmarks/main/README.md"
    r = requests.get(url, timeout=20, headers=HEADERS)
    r.raise_for_status()
    text = r.text
    print("=== 1. PHISH360 README (LINK CONTEXT & DATASET STRUCTURE) ===")
    for line in text.splitlines():
        if any(k in line.lower() for k in ("drive.google", "phish360", "parquet", "html", "screenshot", "license", "size", "zero-day", "zeroday", "dataset", "|")):
            cleaned = line.strip()
            if cleaned:
                print(f"  {cleaned[:160]}")
    return {"url": url, "readme_text": text}


def inspect_phishintention() -> dict[str, Any]:
    print("\n=== 2. PHISHINTENTION / PHISHPEDIA README CHECK ===")
    out: dict[str, Any] = {}
    for repo in ("lindsey98/PhishIntention", "lindsey98/Phishpedia"):
        for branch in ("main", "master"):
            url = f"https://raw.githubusercontent.com/{repo}/{branch}/README.md"
            r = requests.get(url, timeout=15, headers=HEADERS)
            if r.status_code == 200:
                links = re.findall(r"https?://[^\s\)\"'>]+", r.text)
                dl_links = [
                    u.rstrip(".,;:")
                    for u in links
                    if any(k in u.lower() for k in ("drive.google", "dropbox", "zenodo", "onedrive", "zip", "tar", "dataset"))
                ]
                out[repo] = {"branch": branch, "links": dl_links[:12]}
                print(f"  [{repo} @ {branch}] found {len(dl_links)} candidate links:")
                for lk in dl_links[:8]:
                    print(f"    - {lk}")
                break
        if repo not in out:
            out[repo] = {"error": "README not found on main/master"}
            print(f"  [{repo}] README not found on main/master")
    return out


def inspect_hf_datasets() -> dict[str, Any]:
    print("\n=== 3. HUGGING FACE DATASET METADATA & FILE SIZES ===")
    api = HfApi()
    candidates = [
        "shresthsamyak/phishing-website-screenshots",
        "gpm123/phishing-website-screenshots",
        "h1tak3/phishing-html-tokenized",
    ]
    out: dict[str, Any] = {}
    for ds_id in candidates:
        try:
            info = api.dataset_info(ds_id, files_metadata=True)
            lic = next((t.split(":", 1)[1] for t in (info.tags or []) if t.startswith("license:")), "unspecified")
            if info.card_data and getattr(info.card_data, "license", None):
                lic = str(info.card_data.license)
            total_mb = round(sum((s.size or 0) for s in (info.siblings or [])) / (1024**2), 1)
            files = [
                {"file": s.rfilename, "mb": round((s.size or 0) / (1024**2), 2)}
                for s in (info.siblings or [])
                if not s.rfilename.startswith(".")
            ][:8]
            out[ds_id] = {
                "license": lic,
                "downloads_30d": info.downloads,
                "total_size_mb": total_mb,
                "sample_files": files,
            }
            print(f"  {ds_id:45s} | {total_mb:7.1f} MB | lic={lic:12s} | dl={info.downloads}")
            for f in files[:4]:
                print(f"      - {f['file']} ({f['mb']} MB)")
        except Exception as exc:
            out[ds_id] = {"error": str(exc)[:140]}
            print(f"  {ds_id:45s} | ERROR: {exc}")
    return out


def main() -> None:
    payload = {
        "phish360": inspect_phish360_readme(),
        "phishintention_phishpedia": inspect_phishintention(),
        "hf_datasets": inspect_hf_datasets(),
    }
    REPORT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved detailed web source inspection to {REPORT_PATH}")


if __name__ == "__main__":
    main()
