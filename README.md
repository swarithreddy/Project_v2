# PhishGuard Hybrid AI

A modular, multimodal phishing detection engine combining **4 specialized AI brains** (**Text**, **URL**, **Screenshot Vision**, and **HTML Code + DOM**) with **Platt probability calibration**, **missing-modality-aware log-odds fusion**, an **SSRF-safe Playwright live URL scanner**, and a **FastAPI + Web Dashboard** backend running in FP16 on a local 4 GB VRAM GPU (NVIDIA RTX 3050).

---

## Architecture

| Brain | Modality | Production Model | Role |
| :--- | :--- | :--- | :--- |
| **Brain 1** | Email / SMS Text | `distilbert_general_finetuned` | Detects urgency, credential-harvesting language, and social engineering |
| **Brain 2** | URL | `urlbert_tiny_finetuned` | Lexical and structural URL risk scoring (`max_len=64`) |
| **Brain 3** | Webpage Screenshot | `convnext_tiny` (timm, 224x224) | Visual brand/layout analysis trained with hard-negative login/checkout pages |
| **Brain 4** | HTML + DOM | `codebert_finetuned` + `lightgbm_html_baseline` | Neural HTML code analysis (150 KB cap, pruned) paired with fast DOM feature scoring |
| **Fusion** | Multimodal Meta-Learner | Platt Calibration + Log-Odds Stacking | Routes `(URL+HTML)` to Track A meta, `(URL+Vision)` to Track B meta, and arbitrary subsets to reliability-weighted log-odds |

---

## Held-Out Benchmark Results (Domain- & Brand-Disjoint Splits)

### 1. Per-Brain Platt Calibration (Held-Out Test)

| Brain | Platt `(a, b)` | Raw Brier | Calibrated Brier | Raw ECE | Calibrated ECE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `text_distilbert` | `(1.38, +0.10)` | 0.00969 | 0.01044 | 0.01093 | 0.01161 |
| `url_urlbert_on_phish360` | `(0.35, -3.56)` | 0.56889 | **0.21859** | 0.57094 | **0.06870** |
| `html_codebert` | `(0.53, -0.36)` | 0.03265 | **0.02876** | 0.03162 | **0.01243** |
| `html_dom_lgbm` | `(0.59, -0.04)` | 0.03960 | **0.03823** | 0.02940 | **0.01347** |
| `vision_convnext_tiny` | `(0.57, +0.15)` | 0.11027 | **0.10233** | 0.09731 | **0.04614** |

### 2. Brain 4 (HTML) & Track A Paired Web Fusion — Phish360 (`n = 1,576`, Zero Domain Overlap)

| Model | Thr | Acc | Prec | Rec | F1 | ROC-AUC | PR-AUC | FPR | Brier | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lightgbm_dom` (cal) | 0.50 | 0.9511 | 0.9374 | 0.9389 | 0.9382 | 0.9881 | 0.9817 | 0.0409 | 0.03823 | 0.01347 |
| `codebert_finetuned` (cal) | 0.50 | 0.9651 | 0.9536 | 0.9582 | 0.9559 | 0.9948 | 0.9927 | 0.0304 | 0.02876 | 0.01243 |
| **Fused Meta (`URL+CB+DOM`)** | **0.31** | **0.9772** | **0.9607** | **0.9823** | **0.9714** | **0.9953** | **0.9953** | **0.0262** | **0.01791** | **0.01011** |

### 3. Brain 3 (Vision) & Track B Paired Vision Fusion — HF Screenshots (`n = 212` Paired, Brand- & pHash-Disjoint)

| Model | Thr | Acc | Prec | Rec | F1 | ROC-AUC | PR-AUC | FPR | Hard-Neg FPR | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mobilenetv3_large` (full test, `n=242`) | 0.50 | 0.8554 | 0.6935 | 0.7288 | 0.7107 | 0.8525 | 0.7126 | 0.1038 | 0.1481 | 0.13770 |
| `convnext_tiny` (full test, `n=242`) | 0.50 | 0.8719 | 0.8500 | 0.5763 | 0.6869 | 0.8851 | 0.7684 | 0.0328 | 0.0617 | 0.11027 |
| `convnext_tiny` (paired, `n=212`) | 0.50 | 0.9009 | 0.8125 | 0.6341 | 0.7123 | 0.9333 | 0.7964 | 0.0351 | 0.0617 | 0.08108 |
| **Fused Meta (`URL+Vision`)** | **0.23** | **0.9009** | **0.7083** | **0.8293** | **0.7640** | **0.9531** | **0.8159** | **0.0819** | **0.1235** | **0.07232** |

*Warm GPU inference latency on RTX 3050 Laptop GPU (4 GB VRAM, FP16): **~61 ms** for paired `URL + HTML`, **~239 ms** for full 4-brain multimodal scans.*

---

## Quick Start (Local GPU)

### 1. Environment & Pre-Flight Check
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m playwright install chromium
python -m shared.preflight
```

### 2. Launch FastAPI Backend & Web Dashboard
```powershell
uvicorn api.main:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** for the built-in dashboard (or **`http://127.0.0.1:8000/docs`** for interactive OpenAPI docs).

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Built-in Web Dashboard (Live URL Scan + Manual Multi-Modal Scan + Random Test Sample Loader) |
| `GET` | `/health` | Returns server status, active compute device (`cuda`/`cpu`), and fusion config status |
| `POST` | `/scan` | Accepts any subset of `{text, url, html, screenshot_b64}` and returns fused verdict + per-brain calibrated scores |
| `POST` | `/scan-url` | SSRF-safe headless Chromium capture of a public URL (`1920x1080` screenshot + HTML) followed by multimodal inference |
| `GET` | `/random-sample` | Loads a random held-out test sample (`modality=web|vision|text|all`, `label=any|phishing|legitimate`) with ground truth |

---

## Repository Structure

```text
phishguard-hybrid-ai/
├── api/
│   ├── main.py                  # FastAPI server (/scan, /scan-url, /random-sample, /health)
│   └── static/index.html        # Built-in PhishGuard Web Dashboard
├── inference/
│   ├── phishguard_engine.py     # Unified missing-modality FP16 inference & fusion engine
│   └── live_fetcher.py          # SSRF-safe Playwright Chromium HTML + screenshot fetcher
├── shared/
│   ├── preflight.py             # Mandatory .venv / disk / CUDA / VRAM pre-flight gate
│   └── preprocessing/           # URL, text, and HTML DOM feature extractors
├── training/
│   ├── text_training/           # Brain 1: DistilBERT & TF-IDF baselines
│   ├── url_training/            # Brain 2: URLBERT-tiny & lexical baselines
│   ├── vision_training/         # Brain 3: pHash dedup, MobileNetV3-Large vs. ConvNeXt-Tiny
│   ├── html_training/           # Brain 4: Phish360 splits, DOM baselines, CodeBERT fine-tuning
│   └── fusion_training/         # Milestone 5: Platt calibration & log-odds fusion ablations
├── models/fusion/
│   └── phishguard_fusion_config.json
└── evaluation/reports/          # JSON benchmark logs across Milestones 1-5
```
