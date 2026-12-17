"""Milestone 3A: Probe live download links and formats for Phish360 and PhishIntention paired web datasets."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import requests

REPORT_PATH = Path("evaluation/reports/m3_paired_web_sources_audit.json")
HEADERS = {"User-Agent": "PhishGuard-Audit/1.0"}

TARGETS = {
    "phish360_github_readme": "https://raw.githubusercontent.com/almakhamreh/Multimodal-Phishing-Benchmarks/main/README.md",
    "phish360_webpage": "https://web.cs.hacettepe.edu.tr/~selman/phish360-dataset/",
    "phishintention_github_readme": "https://raw.githubusercontent.com/lindsey98/PhishIntention/master/README.md",
}


def extract_download_links(text: str) -> list[str]:
    urls = re.findall(r"https?://[^\s\)\"'>]+", text)
    keywords = ("parquet", "zenodo", "drive.google", "dropbox", "huggingface", "mendeley", "kaggle", "zip", "tar", "phish360", "download")
    seen, out = set(), []
    for u in urls:
        u_clean = u.rstrip(".,;:")
        if any(k in u_clean.lower() for k in keywords) and u_clean not in seen:
            seen.add(u_clean)
            out.append(u_clean)
    return out[:20]


def main() -> None:
    report: dict[str, Any] = {}
    print("=== MILESTONE 3A: PAIRED WEB DATASET SOURCE AUDIT (URL + HTML + SCREENSHOT) ===")
    for name, url in TARGETS.items():
        try:
            r = requests.get(url, timeout=20, headers=HEADERS)
            links = extract_download_links(r.text) if r.status_code == 200 else []
            report[name] = {
                "url": url,
                "status_code": r.status_code,
                "bytes": len(r.content),
                "candidate_download_links": links,
            }
            print(f"\n[{name}] status={r.status_code} | bytes={len(r.content)}")
            for lk in links:
                print(f"  - {lk}")
        except Exception as exc:
            report[name] = {"url": url, "error": str(exc)[:180]}
            print(f"\n[{name}] ERROR: {exc}")

    # Also check Hugging Face Hub for any parquet/multimodal HTML+screenshot phishing datasets
    from huggingface_hub import HfApi
    api = HfApi()
    hf_hits = []
    for q in ("phish360", "phishing html", "phishing screenshot"):
        try:
            for ds in api.list_datasets(search=q, limit=5):
                hf_hits.append({"query": q, "id": ds.id, "downloads": ds.downloads})
        except Exception:
            pass
    report["hf_multimodal_search"] = hf_hits
    if hf_hits:
        print("\n[Hugging Face Hub Matches]")
        for h in hf_hits:
            print(f"  - ({h['query']}) {h['id']} | dl={h['downloads']}")

    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved paired web source audit to {REPORT_PATH}")


if __name__ == "__main__":
    main()
