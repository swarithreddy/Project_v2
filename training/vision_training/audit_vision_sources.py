"""Milestone 4A: Fast read-only audit of Phish360 screenshot archive links and Phishpedia backup metadata."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import requests

REPORT_PATH = Path("evaluation/reports/m4_vision_sources_audit.json")
HEADERS = {"User-Agent": "PhishGuard-Audit/1.0"}

PAGES = {
    "phish360_hacettepe": "https://web.cs.hacettepe.edu.tr/~selman/phish360-dataset/",
    "phish360_humirlab": "https://humirlab.com/phish360/",
    "phishpedia_readme": "https://raw.githubusercontent.com/lindsey98/Phishpedia/main/README.md",
}


def extract_links(text: str) -> list[str]:
    urls = re.findall(r"https?://[^\s\)\"'>]+", text)
    keep = ("drive.google", "zenodo", "dropbox", "onedrive", "kaggle", "mendeley", "zip", "tar", "rar", "7z", "screenshot", "image", "download", "phish360", "dataset")
    seen, out = set(), []
    for u in urls:
        u_clean = u.rstrip(".,;:")
        if any(k in u_clean.lower() for k in keep) and u_clean not in seen:
            seen.add(u_clean)
            out.append(u_clean)
    return out[:25]


def main() -> None:
    report: dict[str, Any] = {}
    print("=== MILESTONE 4A: SCREENSHOT DATASET SOURCE AUDIT (READ-ONLY) ===")
    for name, url in PAGES.items():
        try:
            r = requests.get(url, timeout=20, headers=HEADERS)
            links = extract_links(r.text) if r.status_code == 200 else []
            report[name] = {"url": url, "status": r.status_code, "links": links}
            print(f"\n[{name}] status={r.status_code} | found {len(links)} links")
            for lk in links:
                print(f"  - {lk}")
        except Exception as exc:
            report[name] = {"url": url, "error": str(exc)[:160]}
            print(f"\n[{name}] ERROR: {exc}")

    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Vision source audit to {REPORT_PATH}")


if __name__ == "__main__":
    main()
