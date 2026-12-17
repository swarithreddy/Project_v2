"""Milestone 4B-2: Pre-flight verified pooled-HTTP download, pHash audit, and brand-disjoint Vision splits."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import quote

import imagehash
import numpy as np
import pandas as pd
import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

from shared.preflight import run_preflight

HF_REPO = "shresthsamyak/phishing-website-screenshots"
RAW_DIR = Path("datasets/raw/vision")
META_CSV = RAW_DIR / "metadata.csv"
OUT_DIR = Path("datasets/processed/vision")
REPORT_PATH = Path("evaluation/reports/m4_vision_split_summary.json")
OUT_DIR.mkdir(parents=True, exist_ok=True)

LEGIT_TO_PHISH_RATIO = 3
MAX_WORKERS = 12
SEED = 42

_SESSION = requests.Session()
_ADAPTER = HTTPAdapter(pool_connections=MAX_WORKERS * 2, pool_maxsize=MAX_WORKERS * 2)
_SESSION.mount("https://", _ADAPTER)
_SESSION.headers.update({"User-Agent": "PhishGuard-Dataset/1.0"})


def select_balanced_subset(df: pd.DataFrame) -> pd.DataFrame:
    parts = df["file_name"].astype(str).str.split("/", expand=True)
    df = df.copy()
    df["folder_group"] = parts[1].fillna("unknown").astype(str).str.lower()
    df["page_type_clean"] = df["page_type"].fillna("missing").astype(str).str.lower()

    df = df[(df["is_blank"] != True) & (df["is_captcha"] != True) & (df["is_error_page"] != True)].copy()

    legit_hashes = set(df.loc[df["label"] == 0, "image_hash"].dropna())
    phish_hashes = set(df.loc[df["label"] == 1, "image_hash"].dropna())
    cross_hashes = legit_hashes & phish_hashes
    if cross_hashes:
        df = df[~df["image_hash"].isin(cross_hashes)].copy()

    has_h = df["image_hash"].notna()
    df = pd.concat([
        df[has_h].drop_duplicates(subset=["label", "image_hash"], keep="first"),
        df[~has_h],
    ], ignore_index=True)

    phish_df = df[df["label"] == 1].copy()
    legit_df = df[df["label"] == 0].copy()

    target_legit = min(len(legit_df), len(phish_df) * LEGIT_TO_PHISH_RATIO)
    legit_df = legit_df.sample(frac=1.0, random_state=SEED)
    legit_capped = legit_df.groupby("folder_group", group_keys=False).head(2)

    hard_types = {"login", "signup", "checkout", "dashboard"}
    hard_legit = legit_capped[legit_capped["page_type_clean"].isin(hard_types)]
    other_legit = legit_capped[~legit_capped["page_type_clean"].isin(hard_types)]

    take_hard = hard_legit.head(min(len(hard_legit), int(target_legit * 0.45)))
    rem = target_legit - len(take_hard)
    take_other = other_legit.head(rem)

    selected = pd.concat([phish_df, take_hard, take_other], ignore_index=True)
    selected = selected.drop_duplicates(subset=["file_name"], keep="first").reset_index(drop=True)
    return selected


def download_one(rel_path: str) -> tuple[str, str | None, str | None]:
    local_target = RAW_DIR / rel_path
    if local_target.exists() and local_target.stat().st_size > 0:
        return rel_path, str(local_target), None
    local_target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/{quote(rel_path, safe='/')}"
    for attempt in range(3):
        try:
            r = _SESSION.get(url, timeout=30)
            if r.status_code == 200 and len(r.content) > 0:
                tmp = local_target.with_suffix(local_target.suffix + ".part")
                tmp.write_bytes(r.content)
                tmp.replace(local_target)
                return rel_path, str(local_target), None
            if r.status_code == 429:
                time.sleep(3.0 * (attempt + 1))
                continue
            if attempt == 2:
                return rel_path, None, f"HTTP {r.status_code}"
        except Exception as exc:
            if attempt == 2:
                return rel_path, None, str(exc)[:120]
            time.sleep(1.5 * (attempt + 1))
    return rel_path, None, "download_failed"


def inspect_and_hash(path_str: str) -> dict[str, Any]:
    try:
        with Image.open(path_str) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            arr = np.asarray(rgb.resize((64, 64)), dtype=np.float32)
            std_val = float(arr.std())
            ph = str(imagehash.phash(rgb))
        return {"ok": True, "width": int(w), "height": int(h), "pixel_std": round(std_val, 2), "phash": ph}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:100]}


def main() -> None:
    run_preflight(require_cuda=True, min_free_disk_gb=5.0, required_paths=[META_CSV])

    raw_df = pd.read_csv(META_CSV)
    sel_df = select_balanced_subset(raw_df)
    files = sel_df["file_name"].tolist()
    already_cached = sum(1 for f in files if (RAW_DIR / f).exists() and (RAW_DIR / f).stat().st_size > 0)
    print(f"Selected subset: {len(sel_df)} images (phish={int((sel_df['label']==1).sum())}, legit={int((sel_df['label']==0).sum())}) | Cached: {already_cached} | Remaining: {len(files) - already_cached}")

    # Live HTTP smoke test on the first uncached file (or first file if all cached)
    probe_file = next((f for f in files if not (RAW_DIR / f).exists()), files[0])
    _, test_path, test_err = download_one(probe_file)
    if test_err or not test_path:
        raise RuntimeError(f"Pooled HTTP smoke test failed on {probe_file}: {test_err}")
    print(f"HTTP smoke test passed ({probe_file}). Running {MAX_WORKERS}-worker download...")

    local_paths: dict[str, str] = {}
    failed: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(download_one, f): f for f in files}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Downloading PNGs"):
            rel, lp, err = fut.result()
            if lp and not err:
                local_paths[rel] = lp
            else:
                failed.append({"file": rel, "error": err or "unknown"})

    sel_df["local_path"] = sel_df["file_name"].map(local_paths)
    sel_df = sel_df[sel_df["local_path"].notna()].copy().reset_index(drop=True)
    print(f"Downloaded/verified {len(sel_df)} images | Failed: {len(failed)}")

    widths, heights, stds, phashes, valid_flags = [], [], [], [], []
    for lp in tqdm(sel_df["local_path"].tolist(), desc="Auditing PIL & pHash"):
        info = inspect_and_hash(lp)
        valid_flags.append(info["ok"])
        widths.append(info.get("width", -1))
        heights.append(info.get("height", -1))
        stds.append(info.get("pixel_std", 0.0))
        phashes.append(info.get("phash", ""))

    sel_df["pil_ok"] = valid_flags
    sel_df["actual_w"] = widths
    sel_df["actual_h"] = heights
    sel_df["pixel_std"] = stds
    sel_df["phash"] = phashes

    corrupt_n = int((~sel_df["pil_ok"]).sum())
    blank_n = int((sel_df["pil_ok"] & (sel_df["pixel_std"] < 3.0)).sum())
    clean_df = sel_df[sel_df["pil_ok"] & (sel_df["pixel_std"] >= 3.0)].copy()

    ph_legit = set(clean_df.loc[clean_df["label"] == 0, "phash"])
    ph_phish = set(clean_df.loc[clean_df["label"] == 1, "phash"])
    cross_phash = ph_legit & ph_phish
    if cross_phash:
        clean_df = clean_df[~clean_df["phash"].isin(cross_phash)].copy()
    before_dedup = len(clean_df)
    clean_df = clean_df.drop_duplicates(subset=["phash"], keep="first").reset_index(drop=True)
    phash_dups_removed = before_dedup - len(clean_df)

    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    fold_ids = np.zeros(len(clean_df), dtype=int)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(clean_df, clean_df["label"], clean_df["folder_group"])):
        fold_ids[val_idx] = fold_idx

    keep_cols = [
        "file_name", "local_path", "label", "folder_group", "page_type_clean",
        "url", "actual_w", "actual_h", "phash",
    ]
    train_df = clean_df.loc[fold_ids < 14, keep_cols].reset_index(drop=True)
    val_df = clean_df.loc[(fold_ids >= 14) & (fold_ids < 17), keep_cols].reset_index(drop=True)
    test_df = clean_df.loc[fold_ids >= 17, keep_cols].reset_index(drop=True)

    for a_name, a_df, b_name, b_df in [
        ("train", train_df, "val", val_df),
        ("train", train_df, "test", test_df),
        ("val", val_df, "test", test_df),
    ]:
        assert len(set(a_df["folder_group"]) & set(b_df["folder_group"])) == 0, f"Folder leakage {a_name}/{b_name}!"
        assert len(set(a_df["phash"]) & set(b_df["phash"])) == 0, f"pHash leakage {a_name}/{b_name}!"

    train_df.to_csv(OUT_DIR / "train.csv", index=False)
    val_df.to_csv(OUT_DIR / "val.csv", index=False)
    test_df.to_csv(OUT_DIR / "test.csv", index=False)

    summary = {
        "source": HF_REPO,
        "selected_count": int(len(files)),
        "download_failed": int(len(failed)),
        "corrupt_dropped": corrupt_n,
        "blank_low_std_dropped": blank_n,
        "cross_class_phash_dropped": int(len(cross_phash)),
        "within_class_phash_dups_dropped": int(phash_dups_removed),
        "final_clean_images": int(len(clean_df)),
        "folder_overlap_all_pairs": 0,
        "phash_overlap_all_pairs": 0,
        "splits": {
            name: {
                "rows": int(len(part)),
                "pct": round(len(part) / len(clean_df) * 100, 2),
                "unique_folders": int(part["folder_group"].nunique()),
                "phish_count": int((part["label"] == 1).sum()),
                "legit_count": int((part["label"] == 0).sum()),
                "phish_rate": round(float(part["label"].mean()), 4),
            }
            for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]
        },
    }
    REPORT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== MILESTONE 4B: BRAND-DISJOINT & PHASH-DEDUPLICATED VISION SPLITS READY ===")
    print(f"Corrupt={corrupt_n} | Blank(std<3)={blank_n} | Cross-class pHash={len(cross_phash)} | Dup pHash={phash_dups_removed}")
    for name, s in summary["splits"].items():
        print(
            f"  {name:5s}: n={s['rows']:4d} ({s['pct']:5.2f}%) | folders={s['unique_folders']:4d} "
            f"| phish={s['phish_count']:3d} | legit={s['legit_count']:3d} | phish_rate={s['phish_rate']:.4f}"
        )
    print(f"Saved splits to {OUT_DIR} and summary to {REPORT_PATH}")


if __name__ == "__main__":
    main()
