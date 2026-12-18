# PhishGuard Hybrid AI

A modular, multimodal phishing detection engine combining **4 specialized AI brains** (**Text**, **URL**, **Screenshot Vision**, and **HTML Code + DOM**) with **Platt probability calibration**, **low-FPR missing-modality log-odds fusion**, **domain/brand/TLS threat intelligence**, a **redirect-safe Playwright live URL scanner**, and a **FastAPI + Dual-Theme Web Console** running locally on a 4 GB VRAM GPU (NVIDIA RTX 3050).

---

## Architecture

| Brain | Modality | Production Model | Role |
| :--- | :--- | :--- | :--- |
| **Brain 1** | Email / SMS Text | `distilbert_general_finetuned` | Detects urgency, credential harvesting, and social engineering |
| **Brain 2** | URL | `url_balanced_pipeline.pkl` | Path-balanced char n-gram TF-IDF + LogReg (`n = 37,322` unique URLs) |
| **Brain 3** | Webpage Screenshot | `convnext_tiny` (timm, 224x224) | Visual brand/layout analysis trained with hard-negative login/checkout pages |
| **Brain 4** | HTML + DOM | `codebert_finetuned` + `lightgbm_html_baseline` | SPA-cleaned neural HTML analysis paired with fast DOM feature scoring |
| **Fusion & Intel** | Multimodal Meta-Learner | Platt Calibration + Log-Odds + Domain Intel | Low-FPR Track A/B stacking, cross-brain disagreement guard, PSL/RDAP/WHOIS age, TLS & brand-domain mismatch checks |

---

## Held-Out Benchmark Results (Domain- & Brand-Disjoint Splits)

### Track A (Phish360, `n = 1,576`, Zero Domain Overlap) & Track B (HF Vision, `n = 212` Paired)

| Model | Thr | Precision | Recall | F1 | ROC-AUC | FPR | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Repaired Brain 2 (`url_balanced_pipeline`) | 0.500 | — | — | 0.7950 | 0.9158 | 0.1488 | 0.03390 |
| **Track A Fused (`URL+CB+DOM`, Low-FPR)** | **0.480** | **0.9742** | **0.9695** | **0.9718** | **0.9978** | **0.0168** | **0.00693** |
| **Track B Fused (`URL+Vision`, Low-FPR)** | **0.570** | — | — | **0.7467** | **0.9631** | **0.0351** | — |

---

## Quick Start & Tests

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m playwright install chromium
pytest -v
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open **`http://127.0.0.1:8000`** for the dual-theme Threat Intelligence Console (`Obsidian SOC` Dark / `Porcelain Studio` Light), or **`http://127.0.0.1:8000/docs`** for OpenAPI docs.
