# Milestone 0: Dataset & Pretrained Model Audit Report (PhishGuard-Hybrid-AI)

## 1. Verified Workstation Hardware
- **OS / Python:** Windows 11 / Python 3.12.7
- **CPU / RAM / Disk:** 6 physical (12 logical) cores | 15.4 GB RAM | 151.42 GB free disk
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (4,096 MiB VRAM)
- **Constraint:** All four active neural brains must fit comfortably within 4 GB VRAM (FP16) and 15.4 GB RAM.

## 2. Verified Model Recommendations (All Four Brains)
| Brain | Traditional Baseline | Specialized Pretrained | General Pretrained Control | Weight Size | License |
| :--- | :--- | :--- | :--- | ---: | :--- |
| **Brain 1: Text** | TF-IDF + LightGBM | `cybersectony/phishing-email-detection-distilbert_v2.4.1` | `distilbert-base-uncased` / `microsoft/deberta-v3-small` | 255.4 MB | Apache-2.0 / MIT |
| **Brain 2: URL** | Lexical+OSINT + LightGBM/XGBoost | `CrabInHoney/urlbert-tiny-v4-phishing-classifier` | LightGBM / XGBoost | 14.1 MB | Apache-2.0 |
| **Brain 3: Vision** | Layout/HOG + LightGBM | Phishpedia reference + `openai/clip-vit-base-patch32` (frozen brand similarity) | `timm/mobilenetv3_large_100.ra_in1k` / `facebook/convnext-tiny-224` | 21.0 MB (+577 MB optional CLIP) | Apache-2.0 / MIT |
| **Brain 4: HTML** | BeautifulSoup DOM + LightGBM | Pruned DOM + `microsoft/markuplm-base` | `microsoft/codebert-base` | 263.7 MB / 475.5 MB | MIT (upstream) |

- **Deprioritized:** `ealvaradob/bert-finetuned-phishing` (1,278.6 MB, too large for 4 GB VRAM fine-tuning) and `r3ddkahili/final-complete-malicious-url-model` (417.7 MB, 30x larger than URLBERT-tiny).

## 3. Verified Dataset Sources & Leakage Policy
- **URL:** UCI PhiUSIIL (`CC BY 4.0`, HTTP 200) — domain-disjoint (`eTLD+1`) splits.
- **Text:** Nazario Phishing Corpus + SpamAssassin Public Corpus (HTTP 200) — header-stripped, deduplicated, sender/campaign-disjoint splits.
- **Paired Web (URL + HTML + Screenshot):** `lindsey98/Phishpedia` & `lindsey98/PhishIntention` (`CC0-1.0`, HTTP 200) — `pHash` + `eTLD+1` deduplicated, single locked split for Brains 2/3/4 and Multimodal Fusion.
- **Deprioritized:** `S-Abdelnabi/VisualPhishNet` (unspecified license).
- **No Artificial Pairing:** Fusion training uses only genuinely paired web records with modality dropout; Text integrates via calibrated decision-level fusion.

## 4. Raw Verification Artifact
- Machine-readable audit log saved at `evaluation/reports/m0_audit_raw.json`.
