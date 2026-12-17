"""Milestone 4B-0: Pre-flight check + zero-waste size/schema probe for Phishpedia Drive and HF metadata.csv."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from huggingface_hub import hf_hub_download

from shared.preflight import run_preflight

PHISHPEDIA_FILE_ID = "12ypEMPRQ43zGRqHGut0Esq2z5en0DH4g"
HF_REPO = "shresthsamyak/phishing-website-screenshots"
RAW_DIR = Path("datasets/raw/vision")
REPORT_PATH = Path("evaluation/reports/m4_vision_preflight_probe.json")
RAW_DIR.mkdir(parents=True, exist_ok=True)


def probe_drive_file(file_id: str) -> dict[str, Any]:
    url = f"https://drive.google.com/uc?export=download&id={file_id}"
    r = requests.get(url, stream=True, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
    ctype = r.headers.get("Content-Type", "")
    clen = r.headers.get("Content-Length")
    cdisp = r.headers.get("Content-Disposition", "")
    info: dict[str, Any] = {
        "file_id": file_id,
        "status": r.status_code,
        "content_type": ctype,
        "content_length_mb": round(int(clen) / (1024**2), 2) if clen and clen.isdigit() else None,
        "content_disposition": cdisp,
    }
    if "text/html" in ctype.lower():
        html = r.raw.read(65536).decode("utf-8", errors="ignore")
        name_m = re.search(r'<span class="uc-name-size"><a[^>]*>([^<]+)</a>\s*\(([^)]+)\)', html)
        if name_m:
            info["drive_filename"] = name_m.group(1).strip()
            info["drive_size_text"] = name_m.group(2).strip()
        else:
            title_m = re.search(r"<title>([^<]+)</title>", html, re.IGNORECASE)
            info["html_title"] = title_m.group(1).strip() if title_m else "unknown"
            size_m = re.search(r"\((\d+(?:\.\d+)?\s*[KMGT]?B)\)", html)
            if size_m:
                info["drive_size_text"] = size_m.group(1)
    r.close()
    return info


def probe_hf_metadata() -> dict[str, Any]:
    csv_path = hf_hub_download(repo_id=HF_REPO, filename="metadata.csv", repo_type="dataset", local_dir=str(RAW_DIR))
    df = pd.read_csv(csv_path)
    out = {
        "local_path": csv_path,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "sample_rows": df.head(3).to_dict(orient="records"),
    }
    return out


def main() -> None:
    run_preflight(require_cuda=True, min_free_disk_gb=20.0)

    print("=== 1. PHISHPEDIA GOOGLE DRIVE ARCHIVE PROBE ===")
    drive_info = probe_drive_file(PHISHPEDIA_FILE_ID)
    for k, v in drive_info.items():
        print(f"  {k:22s}: {v}")

    print("\n=== 2. HUGGING FACE metadata.csv PROBE ===")
    hf_info = probe_hf_metadata()
    print(f"  Rows    : {hf_info['rows']}")
    print(f"  Columns : {hf_info['columns']}")
    for row in hf_info["sample_rows"]:
        print(f"  Sample  : {row}")

    payload = {"phishpedia_drive": drive_info, "hf_metadata": hf_info}
    REPORT_PATH.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved pre-download probe to {REPORT_PATH}")


if __name__ == "__main__":
    main()
