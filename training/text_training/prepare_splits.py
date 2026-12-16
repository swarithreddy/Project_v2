"""Milestone 2B-1: Decode MIME subjects, strip mailing-list tags, deduplicate, and build sender-disjoint splits."""

from __future__ import annotations

import hashlib
import json
import re
from email.header import decode_header, make_header
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

RAW_CSV = Path("datasets/raw/text/audited_raw_emails.csv")
OUT_DIR = Path("datasets/processed/text")
REPORT_PATH = Path("evaluation/reports/m2_text_split_summary.json")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def decode_mime_subject(raw_subj: str) -> str:
    s = str(raw_subj or "").strip()
    if "=?" in s:
        try:
            s = str(make_header(decode_header(s)))
        except Exception:
            pass
    # Strip leading mailing-list tags like [zzzzteana], [IRR], [Razor-users]
    s = re.sub(r"^(?:(?:re|fwd?)\s*:\s*)*(\[[A-Za-z0-9._\- ]{2,25}\]\s*)+", "", s, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", s).strip()


def clean_body(raw_body: str) -> str:
    return re.sub(r"\s+", " ", str(raw_body or "")).strip()


def main() -> None:
    df = pd.read_csv(RAW_CSV)
    orig_rows = len(df)

    df["subject_clean"] = df["subject"].fillna("").map(decode_mime_subject)
    df["body_clean"] = df["body"].fillna("").map(clean_body)
    df["text"] = ("Subject: " + df["subject_clean"] + "\n\n" + df["body_clean"]).str.strip()
    df["text_hash"] = df["text"].map(lambda s: hashlib.sha256(s.lower().encode("utf-8", errors="ignore")).hexdigest())

    # Deduplicate exact cleaned texts
    df = df.drop_duplicates(subset=["text_hash"], keep="first").reset_index(drop=True)
    df["sender_group"] = df["sender_domain"].fillna("unknown").astype(str).str.lower()
    # Prevent all "unknown" senders from collapsing into a single giant group
    unknown_mask = df["sender_group"].isin(["unknown", "", "nan"])
    df.loc[unknown_mask, "sender_group"] = "unknown_" + df.loc[unknown_mask, "text_hash"].str[:12]

    # 20-fold StratifiedGroupKFold by sender_group -> 14 train (70%), 3 val (15%), 3 test (15%)
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)
    fold_ids = np.zeros(len(df), dtype=int)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, df["label"], df["sender_group"])):
        fold_ids[val_idx] = fold_idx

    cols = ["text", "subject_clean", "label", "subgroup", "sender_group", "source"]
    train_df = df.loc[fold_ids < 14, cols].reset_index(drop=True)
    val_df = df.loc[(fold_ids >= 14) & (fold_ids < 17), cols].reset_index(drop=True)
    test_df = df.loc[fold_ids >= 17, cols].reset_index(drop=True)

    # Strict zero-overlap sender assertions
    tr_g, va_g, te_g = set(train_df["sender_group"]), set(val_df["sender_group"]), set(test_df["sender_group"])
    assert len(tr_g & va_g) == 0, "Sender leakage between train and val!"
    assert len(tr_g & te_g) == 0, "Sender leakage between train and test!"
    assert len(va_g & te_g) == 0, "Sender leakage between val and test!"

    train_df.to_csv(OUT_DIR / "train.csv", index=False)
    val_df.to_csv(OUT_DIR / "val.csv", index=False)
    test_df.to_csv(OUT_DIR / "test.csv", index=False)

    summary = {
        "original_rows": orig_rows,
        "deduplicated_rows": int(len(df)),
        "removed_duplicates": int(orig_rows - len(df)),
        "sender_overlap_train_val": 0,
        "sender_overlap_train_test": 0,
        "sender_overlap_val_test": 0,
        "splits": {
            name: {
                "rows": int(len(part)),
                "pct": round(len(part) / len(df) * 100, 2),
                "unique_senders": int(part["sender_group"].nunique()),
                "phish_rate": round(float(part["label"].mean()), 4),
                "hard_ham_count": int((part["subgroup"] == "sa_hard_ham").sum()),
            }
            for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]
        },
    }
    REPORT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== MILESTONE 2B: SENDER-DISJOINT EMAIL SPLITS READY ===")
    print(f"Deduplicated: {orig_rows} -> {len(df)} unique emails")
    for name, s in summary["splits"].items():
        print(
            f"  {name:5s}: n={s['rows']:4d} ({s['pct']:5.2f}%) | senders={s['unique_senders']:4d} "
            f"| phish_rate={s['phish_rate']:.4f} | hard_ham={s['hard_ham_count']}"
        )
    print(f"Saved splits to {OUT_DIR} and summary to {REPORT_PATH}")


if __name__ == "__main__":
    main()
