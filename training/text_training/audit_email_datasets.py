"""Milestone 2A: Download and forensically audit raw Nazario (phishing) + SpamAssassin (ham/hard_ham) emails."""

from __future__ import annotations

import email
import hashlib
import json
import mailbox
import re
import tarfile
from email import policy
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import pandas as pd
import requests

NAZARIO_INDEX = "https://monkey.org/~jose/phishing/"
SA_INDEX = "https://spamassassin.apache.org/old/publiccorpus/"

RAW_DIR = Path("datasets/raw/text")
OUT_CSV = RAW_DIR / "audited_raw_emails.csv"
REPORT_PATH = Path("evaluation/reports/m2_email_audit.json")
RAW_DIR.mkdir(parents=True, exist_ok=True)


class _HTMLStripper(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._chunks: list[str] = []
        self._skip = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in ("script", "style"):
            self._skip = True

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style"):
            self._skip = False

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self._chunks.append(data)

    def get_text(self) -> str:
        return " ".join(self._chunks)


def strip_html(raw_html: str) -> str:
    parser = _HTMLStripper()
    try:
        parser.feed(raw_html)
        return parser.get_text()
    except Exception:
        return re.sub(r"<[^>]+>", " ", raw_html)


def clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def extract_sender_domain(from_header: str) -> str:
    m = re.search(r"@([A-Za-z0-9.\-]+\.[A-Za-z]{2,})", str(from_header or ""))
    return m.group(1).lower() if m else "unknown"


def extract_body(msg: email.message.Message) -> str:
    plain_parts, html_parts = [], []
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_disposition() == "attachment":
                continue
            ctype = (part.get_content_type() or "").lower()
            try:
                payload = part.get_payload(decode=True)
                if not payload:
                    continue
                charset = part.get_content_charset() or "utf-8"
                decoded = payload.decode(charset, errors="replace")
            except Exception:
                continue
            if ctype == "text/plain":
                plain_parts.append(decoded)
            elif ctype == "text/html":
                html_parts.append(strip_html(decoded))
    else:
        ctype = (msg.get_content_type() or "").lower()
        try:
            payload = msg.get_payload(decode=True)
            charset = msg.get_content_charset() or "utf-8"
            decoded = payload.decode(charset, errors="replace") if payload else str(msg.get_payload() or "")
        except Exception:
            decoded = ""
        if ctype == "text/html":
            html_parts.append(strip_html(decoded))
        else:
            plain_parts.append(decoded)

    body = " ".join(plain_parts) if plain_parts else " ".join(html_parts)
    return clean_ws(body)


def download_file(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"Downloading {url} -> {dest.name} ...")
    with requests.get(url, stream=True, timeout=60, headers={"User-Agent": "PhishGuard-Audit/1.0"}) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
    return dest


def fetch_nazario_files(max_files: int = 8) -> list[Path]:
    r = requests.get(NAZARIO_INDEX, timeout=30, headers={"User-Agent": "PhishGuard-Audit/1.0"})
    r.raise_for_status()
    hrefs = re.findall(r'href="([^"]+)"', r.text)
    candidates = [
        h for h in hrefs
        if re.match(r"^phishing-20\d{2}$", h) or h in ("phishing3.mbox", "phishing2.mbox")
    ]
    # Prioritize most recent yearly archives first
    yearly = sorted([h for h in candidates if h.startswith("phishing-20")], reverse=True)
    selected = yearly[:max_files] if yearly else candidates[:max_files]
    paths = []
    for name in selected:
        paths.append(download_file(urljoin(NAZARIO_INDEX, name), RAW_DIR / name))
    return paths


def fetch_spamassassin_ham() -> list[tuple[str, Path]]:
    r = requests.get(SA_INDEX, timeout=30, headers={"User-Agent": "PhishGuard-Audit/1.0"})
    r.raise_for_status()
    hrefs = re.findall(r'href="([^"]+\.tar\.bz2)"', r.text)
    selected: list[tuple[str, str]] = []
    for target in ("easy_ham.tar.bz2", "easy_ham_2.tar.bz2", "hard_ham.tar.bz2"):
        matches = sorted([h for h in hrefs if h.endswith(target)], reverse=True)
        if matches:
            sub = "sa_hard_ham" if "hard_ham" in target else "sa_easy_ham"
            selected.append((sub, matches[0]))
    out = []
    for sub, fname in selected:
        out.append((sub, download_file(urljoin(SA_INDEX, fname), RAW_DIR / fname)))
    return out


def parse_nazario(paths: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for p in paths:
        try:
            mbox = mailbox.mbox(p)
            for msg in mbox:
                subj = clean_ws(str(msg.get("Subject", "") or ""))
                body = extract_body(msg)
                sender_dom = extract_sender_domain(str(msg.get("From", "") or ""))
                rows.append({
                    "source": f"nazario:{p.name}",
                    "subgroup": "nazario_phish",
                    "label": 1,
                    "sender_domain": sender_dom,
                    "subject": subj[:500],
                    "body": body[:8000],
                })
        except Exception as exc:
            print(f"Warning: skipped {p.name}: {exc}")
    return rows


def parse_spamassassin(archives: list[tuple[str, Path]]) -> list[dict[str, Any]]:
    rows = []
    for subgroup, tar_path in archives:
        with tarfile.open(tar_path, "r:bz2") as tf:
            for member in tf.getmembers():
                if not member.isfile() or member.name.endswith("cmds"):
                    continue
                f = tf.extractfile(member)
                if not f:
                    continue
                raw_bytes = f.read()
                try:
                    msg = email.message_from_bytes(raw_bytes, policy=policy.compat32)
                except Exception:
                    continue
                subj = clean_ws(str(msg.get("Subject", "") or ""))
                body = extract_body(msg)
                sender_dom = extract_sender_domain(str(msg.get("From", "") or ""))
                rows.append({
                    "source": f"sa:{tar_path.name}",
                    "subgroup": subgroup,
                    "label": 0,
                    "sender_domain": sender_dom,
                    "subject": subj[:500],
                    "body": body[:8000],
                })
    return rows


def main() -> None:
    naz_paths = fetch_nazario_files(max_files=8)
    sa_archives = fetch_spamassassin_ham()

    print("\nParsing raw emails (stripping transport/archive headers)...")
    rows = parse_nazario(naz_paths) + parse_spamassassin(sa_archives)
    df = pd.DataFrame(rows)

    df["text"] = (df["subject"].fillna("") + "\n" + df["body"].fillna("")).str.strip()
    df["char_len"] = df["text"].str.len()
    df["text_hash"] = df["text"].map(lambda s: hashlib.sha256(s.lower().encode("utf-8", errors="ignore")).hexdigest())

    empty_or_tiny = int((df["char_len"] < 20).sum())
    exact_dups = int(df.duplicated(subset=["text_hash"]).sum())
    conflicting = int((df.groupby("text_hash")["label"].nunique() > 1).sum())

    df.to_csv(OUT_CSV, index=False)

    print("\n=== MILESTONE 2A: RAW EMAIL DATASET AUDIT ===")
    print(f"  Total parsed emails        : {len(df)}")
    print(f"  By subgroup                : {df['subgroup'].value_counts().to_dict()}")
    print(f"  By canonical label (1=ph)  : {df['label'].value_counts().to_dict()}")
    print(f"  Tiny/empty (<20 chars)     : {empty_or_tiny}")
    print(f"  Exact duplicate texts      : {exact_dups}")
    print(f"  Conflicting-label texts    : {conflicting}")
    print(f"  Unique sender domains      : {int(df['sender_domain'].nunique())}")
    print(f"  Median char length (0 vs 1): {df.groupby('label')['char_len'].median().to_dict()}")

    for lbl in (0, 1):
        print(f"\n[Label == {lbl}] sample subjects:")
        for s in df.loc[(df["label"] == lbl) & (df["subject"].str.len() > 5), "subject"].head(4).tolist():
            print(f"  - {s[:110]}")

    summary = {
        "total_parsed": int(len(df)),
        "by_subgroup": {str(k): int(v) for k, v in df["subgroup"].value_counts().items()},
        "by_label": {str(k): int(v) for k, v in df["label"].value_counts().items()},
        "tiny_under_20_chars": empty_or_tiny,
        "exact_duplicate_texts": exact_dups,
        "conflicting_label_texts": conflicting,
        "unique_sender_domains": int(df["sender_domain"].nunique()),
        "median_char_len_by_label": {str(k): float(v) for k, v in df.groupby("label")["char_len"].median().items()},
        "nazario_files": [p.name for p in naz_paths],
        "spamassassin_archives": [p.name for _, p in sa_archives],
    }
    REPORT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved parsed emails to {OUT_CSV} and audit report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
