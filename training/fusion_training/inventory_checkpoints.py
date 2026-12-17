"""Milestone 5A: Pre-flight inventory of all 4 Brain checkpoints and paired-modality split coverage."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from shared.preflight import run_preflight

REPORT_PATH = Path("evaluation/reports/m5_preflight_inventory.json")


def list_artifacts(root: Path) -> list[dict[str, object]]:
    if not root.exists():
        return []
    items = []
    for p in sorted(root.iterdir()):
        if p.name.startswith("__"):
            continue
        if p.is_dir():
            size_mb = round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / (1024**2), 2)
            files = [f.name for f in sorted(p.iterdir()) if f.is_file()][:6]
            items.append({"path": str(p), "type": "dir", "size_mb": size_mb, "sample_files": files})
        elif p.is_file():
            items.append({"path": str(p), "type": "file", "size_mb": round(p.stat().st_size / (1024**2), 2)})
    return items


def main() -> None:
    run_preflight(require_cuda=True, min_free_disk_gb=2.0, min_free_vram_mb=1500.0)

    brains = {}
    print("=== 1. SAVED CHECKPOINTS ACROSS ALL 4 BRAINS ===")
    for b in ("url", "text", "html", "vision"):
        arts = list_artifacts(Path("models") / b)
        brains[b] = arts
        print(f"\n[models/{b}] ({len(arts)} artifacts)")
        for a in arts:
            print(f"  - {a['path']} ({a['size_mb']} MB)")

    print("\n=== 2. PAIRED-MODALITY SPLIT COVERAGE ===")
    web_val = pd.read_parquet("datasets/processed/web/val.parquet", columns=["url", "label"])
    web_test = pd.read_parquet("datasets/processed/web/test.parquet", columns=["url", "label"])
    vis_val = pd.read_csv("datasets/processed/vision/val.csv")
    vis_test = pd.read_csv("datasets/processed/vision/test.csv")

    coverage = {
        "phish360_url_plus_html": {
            "val_rows": int(len(web_val)),
            "test_rows": int(len(web_test)),
            "val_phish_rate": round(float(web_val["label"].mean()), 4),
            "test_phish_rate": round(float(web_test["label"].mean()), 4),
        },
        "hf_vision_url_plus_screenshot": {
            "val_total": int(len(vis_val)),
            "val_with_url": int(vis_val["url"].notna().sum()),
            "test_total": int(len(vis_test)),
            "test_with_url": int(vis_test["url"].notna().sum()),
        },
    }
    print(f"  Phish360 (URL + HTML)        : val={coverage['phish360_url_plus_html']['val_rows']} | test={coverage['phish360_url_plus_html']['test_rows']}")
    print(
        f"  HF Vision (URL + Screenshot) : val={coverage['hf_vision_url_plus_screenshot']['val_with_url']}/{coverage['hf_vision_url_plus_screenshot']['val_total']} with URL | "
        f"test={coverage['hf_vision_url_plus_screenshot']['test_with_url']}/{coverage['hf_vision_url_plus_screenshot']['test_total']} with URL"
    )

    REPORT_PATH.write_text(json.dumps({"brains": brains, "paired_coverage": coverage}, indent=2), encoding="utf-8")
    print(f"\nSaved Milestone 5A inventory to {REPORT_PATH}")


if __name__ == "__main__":
    main()
