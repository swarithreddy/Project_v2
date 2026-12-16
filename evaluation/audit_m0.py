"""Milestone 0: Live Hardware, Pretrained Model, and Dataset Audit (Read-Only)."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

import psutil
import requests
from huggingface_hub import HfApi

OUT_PATH = Path("evaluation/reports/m0_audit_raw.json")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

SHORTLISTED_MODELS = {
    "text_specialized": [
        "cybersectony/phishing-email-detection-distilbert_v2.4.1",
        "ealvaradob/bert-finetuned-phishing",
    ],
    "text_general": [
        "distilbert-base-uncased",
        "microsoft/deberta-v3-small",
    ],
    "url_specialized": [
        "CrabInHoney/urlbert-tiny-v4-phishing-classifier",
        "r3ddkahili/final-complete-malicious-url-model",
    ],
    "vision_general": [
        "openai/clip-vit-base-patch32",
        "timm/mobilenetv3_large_100.ra_in1k",
        "facebook/convnext-tiny-224",
    ],
    "html_general": [
        "microsoft/codebert-base",
        "microsoft/markuplm-base",
    ],
}

DATASET_URLS = {
    "PhiUSIIL_UCI": "https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset",
    "Nazario_Phishing_Corpus": "https://monkey.org/~jose/phishing/",
    "SpamAssassin_Public_Corpus": "https://spamassassin.apache.org/old/publiccorpus/",
}

GITHUB_REPOS = [
    "lindsey98/Phishpedia",
    "lindsey98/PhishIntention",
    "S-Abdelnabi/VisualPhishNet",
]


def audit_hardware() -> dict[str, Any]:
    disk = shutil.disk_usage(".")
    gpu_info = "None detected"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if out:
            gpu_info = out
    except Exception:
        pass

    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "free_disk_gb": round(disk.free / (1024**3), 2),
        "gpu": gpu_info,
    }


def extract_license(info: Any) -> str:
    if info.card_data and getattr(info.card_data, "license", None):
        return str(info.card_data.license)
    for tag in (info.tags or []):
        if tag.startswith("license:"):
            return tag.split(":", 1)[1]
    return "unspecified"


def audit_hf_model(api: HfApi, repo_id: str) -> dict[str, Any]:
    try:
        info = api.model_info(repo_id, files_metadata=True)
        weight_exts = (".safetensors", ".bin", ".pt", ".onnx")
        weight_bytes = sum(
            (s.size or 0)
            for s in (info.siblings or [])
            if s.rfilename.endswith(weight_exts) and "optimizer" not in s.rfilename
        )
        # Avoid double-counting if both .safetensors and .bin exist
        safe_bytes = sum((s.size or 0) for s in (info.siblings or []) if s.rfilename.endswith(".safetensors"))
        bin_bytes = sum((s.size or 0) for s in (info.siblings or []) if s.rfilename.endswith(".bin"))
        effective_bytes = safe_bytes if safe_bytes > 0 else (bin_bytes if bin_bytes > 0 else weight_bytes)

        datasets_tags = [t.split(":", 1)[1] for t in (info.tags or []) if t.startswith("dataset:")]
        return {
            "repo_id": repo_id,
            "available": True,
            "license": extract_license(info),
            "weight_size_mb": round(effective_bytes / (1024**2), 1),
            "downloads_30d": info.downloads,
            "pipeline_tag": info.pipeline_tag or "unknown",
            "datasets_tagged": datasets_tags,
        }
    except Exception as exc:
        return {"repo_id": repo_id, "available": False, "error": str(exc)[:140]}


def discover_hf_phishing_models(api: HfApi) -> dict[str, list[dict[str, Any]]]:
    queries = {"phishing_top": "phishing", "phishing_html": "phishing html", "phishing_url": "phishing url"}
    found: dict[str, list[dict[str, Any]]] = {}
    for key, q in queries.items():
        items = []
        try:
            for m in api.list_models(search=q, sort="downloads", direction=-1, limit=8):
                lic = next((t.split(":", 1)[1] for t in (m.tags or []) if t.startswith("license:")), "unspecified")
                items.append({
                    "repo_id": m.id,
                    "downloads_30d": m.downloads,
                    "license": lic,
                    "pipeline_tag": m.pipeline_tag or "unknown",
                })
        except Exception as exc:
            items.append({"error": str(exc)[:120]})
        found[key] = items
    return found


def audit_datasets(api: HfApi) -> dict[str, Any]:
    web_checks = {}
    for name, url in DATASET_URLS.items():
        try:
            r = requests.get(url, timeout=10, headers={"User-Agent": "PhishGuard-Audit/1.0"})
            web_checks[name] = {"url": url, "status_code": r.status_code, "reachable": r.status_code == 200}
        except Exception as exc:
            web_checks[name] = {"url": url, "reachable": False, "error": str(exc)[:120]}

    gh_checks = {}
    for repo in GITHUB_REPOS:
        try:
            r = requests.get(f"https://api.github.com/repos/{repo}", timeout=10)
            if r.status_code == 200:
                j = r.json()
                gh_checks[repo] = {
                    "reachable": True,
                    "license": (j.get("license") or {}).get("spdx_id", "unspecified"),
                    "stars": j.get("stargazers_count"),
                    "updated_at": j.get("updated_at"),
                }
            else:
                gh_checks[repo] = {"reachable": False, "status_code": r.status_code}
        except Exception as exc:
            gh_checks[repo] = {"reachable": False, "error": str(exc)[:120]}

    hf_datasets = []
    try:
        for ds in api.list_datasets(search="phishing", sort="downloads", direction=-1, limit=12):
            lic = next((t.split(":", 1)[1] for t in (ds.tags or []) if t.startswith("license:")), "unspecified")
            hf_datasets.append({"id": ds.id, "downloads_30d": ds.downloads, "license": lic})
    except Exception as exc:
        hf_datasets.append({"error": str(exc)[:120]})

    return {"web_sources": web_checks, "github_vision_html_repos": gh_checks, "hf_phishing_datasets": hf_datasets}


def main() -> None:
    api = HfApi()
    hw = audit_hardware()
    print("=== 1. HARDWARE AUDIT ===")
    for k, v in hw.items():
        print(f"  {k:20s}: {v}")

    print("\n=== 2. SHORTLISTED PRETRAINED MODELS (LIVE HF HUB) ===")
    model_results: dict[str, list[dict[str, Any]]] = {}
    for group, repos in SHORTLISTED_MODELS.items():
        model_results[group] = []
        print(f"\n[{group}]")
        for repo in repos:
            res = audit_hf_model(api, repo)
            model_results[group].append(res)
            if res["available"]:
                print(
                    f"  OK   | {repo:54s} | {res['weight_size_mb']:6.1f} MB | lic={res['license']:12s} | dl={res['downloads_30d']}"
                )
            else:
                print(f"  FAIL | {repo:54s} | {res.get('error')}")

    print("\n=== 3. HF HUB PHISHING MODEL DISCOVERY ===")
    discovered = discover_hf_phishing_models(api)
    for key, items in discovered.items():
        print(f"\n[{key}]")
        for it in items:
            if "repo_id" in it:
                print(f"  {it['repo_id']:55s} | dl={str(it['downloads_30d']):7s} | lic={it['license']}")

    print("\n=== 4. DATASET REACHABILITY & LICENSE AUDIT ===")
    ds_results = audit_datasets(api)
    for name, info in ds_results["web_sources"].items():
        print(f"  WEB  | {name:28s} | reachable={info.get('reachable')} | status={info.get('status_code', info.get('error'))}")
    for repo, info in ds_results["github_vision_html_repos"].items():
        print(f"  GH   | {repo:28s} | reachable={info.get('reachable')} | lic={info.get('license')} | stars={info.get('stars')}")
    print("\n[Top HF Hub Phishing Datasets]")
    for ds in ds_results["hf_phishing_datasets"]:
        if "id" in ds:
            print(f"  HF   | {ds['id']:48s} | dl={str(ds['downloads_30d']):7s} | lic={ds['license']}")

    payload = {
        "hardware": hw,
        "shortlisted_models": model_results,
        "discovered_hf_models": discovered,
        "datasets": ds_results,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved full audit JSON to {OUT_PATH}")


if __name__ == "__main__":
    main()
