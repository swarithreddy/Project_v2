"""Unified thread-safe, missing-modality PhishGuard Hybrid AI inference engine."""

from __future__ import annotations

import io
import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import joblib
import numpy as np
import timm
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from inference.domain_intel import analyze_domain_signals
from shared.preprocessing.html_features import extract_html_features, prune_html_for_transformer

logger = logging.getLogger("phishguard.engine")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "models" / "fusion" / "phishguard_fusion_config.json"
_NOISE_TAGS_RE = re.compile(r"<(script|style|svg|noscript)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)


def _resolve_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def normalize_url(raw: str) -> str:
    s = (raw or "").strip()
    if not s:
        return ""
    if "://" not in s:
        s = "https://" + s
    p = urlparse(s)
    scheme = p.scheme.lower()
    host = (p.hostname or "").lower()
    port = f":{p.port}" if p.port and p.port not in (80, 443) else ""
    path = "" if (p.path or "") == "/" else p.path
    query = f"?{p.query}" if p.query else ""
    return f"{scheme}://{host}{port}{path}{query}"


def prepare_html_for_codebert(raw_html: str) -> str:
    """Shared SPA-safe HTML cleaner used by both calibration and live inference."""
    stripped = _NOISE_TAGS_RE.sub(" ", (raw_html or "")[:600000])
    return prune_html_for_transformer(stripped[:150000])


def _prob_to_logit(p: float) -> float:
    p_clip = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return float(np.log(p_clip / (1.0 - p_clip)))


def _sigmoid(z: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))))


def _apply_platt(p: float, cal: dict[str, float]) -> float:
    return _sigmoid(cal["a"] * _prob_to_logit(p) + cal["b"])


def _build_risk_summary(
    verdict: str,
    scores: dict[str, dict[str, float]],
    dom_sig: dict[str, Any],
) -> str:
    labels = {
        "text": "Email/SMS text",
        "url": "URL structure",
        "html_neural": "HTML code",
        "html_dom": "DOM form tree",
        "vision": "Visual layout",
    }
    high = [labels[k] for k, v in scores.items() if v["calibrated"] >= 0.65]
    low = [labels[k] for k, v in scores.items() if v["calibrated"] <= 0.35]
    notes = dom_sig.get("notes") or []

    parts: list[str] = []
    if dom_sig.get("brand_mismatch"):
        parts.append(f"Page claims '{dom_sig['brand_mismatch']}' on an unrelated domain ({dom_sig.get('registrable_domain')}).")
    if dom_sig.get("external_form_action"):
        parts.append("Form submits credentials to an external domain.")
    if dom_sig.get("tls_error"):
        parts.append("TLS/SSL certificate validation failed.")

    if verdict == "PHISHING":
        if high:
            parts.append(f"High phishing confidence from {', '.join(high)}.")
        else:
            parts.append("Combined multimodal risk signals exceeded the high-risk threshold.")
    elif verdict == "SUSPICIOUS":
        if high and low:
            parts.append(f"Mixed signals: {', '.join(high)} flagged risk while {', '.join(low)} appeared benign.")
        elif high:
            parts.append(f"Elevated risk detected in {', '.join(high)}; manual review recommended.")
        else:
            parts.append("Borderline multimodal score warrants manual verification.")
    else:
        if any(n.startswith("restricted_verified_tld:") for n in notes):
            parts.append(f"Verified institutional domain ({dom_sig.get('registrable_domain')}) with no external form exfiltration.")
        elif low:
            parts.append(f"Low risk across {', '.join(low)}.")
        else:
            parts.append("No strong phishing indicators detected across active modalities.")
    return " ".join(parts)


class PhishGuardEngine:
    """Thread-safe calibrated PhishGuard inference & missing-modality fusion engine."""

    def __init__(self, config_path: Path = CONFIG_PATH, device: str | None = None) -> None:
        resolved_cfg = _resolve_path(config_path)
        self.cfg = json.loads(resolved_cfg.read_text(encoding="utf-8"))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.use_amp = self.device.type == "cuda"
        self._lock = threading.Lock()

        self._hf_cache: dict[str, tuple[Any, Any, int]] = {}
        self._url_backend = self.cfg["checkpoints"].get("url_backend", "hf")
        self._url_pipe = (
            joblib.load(_resolve_path(self.cfg["checkpoints"]["url"]))
            if self._url_backend == "sklearn_pipeline"
            else None
        )
        self._lgbm_dom = joblib.load(_resolve_path(self.cfg["checkpoints"]["html_dom"]))
        self._meta_web = joblib.load(_resolve_path("models/fusion/meta_web_url_html.pkl"))
        self._meta_vis = joblib.load(_resolve_path("models/fusion/meta_url_vision.pkl"))
        self._vision_model: torch.nn.Module | None = None
        self._vision_tf: transforms.Compose | None = None

    def _get_hf(self, key: str, default_max_len: int) -> tuple[Any, Any, int]:
        if key not in self._hf_cache:
            model_dir = str(_resolve_path(self.cfg["checkpoints"][key]))
            tok = AutoTokenizer.from_pretrained(model_dir)
            mdl = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
            pos_limit = getattr(mdl.config, "max_position_embeddings", default_max_len)
            if getattr(mdl.config, "model_type", "") in ("roberta", "camembert", "xlm-roberta"):
                pos_limit -= 2
            self._hf_cache[key] = (tok, mdl, min(default_max_len, pos_limit))
        return self._hf_cache[key]

    @torch.inference_mode()
    def _predict_hf(self, key: str, text: str, default_max_len: int) -> float:
        tok, mdl, max_len = self._get_hf(key, default_max_len)
        enc = tok([text], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.amp.autocast("cuda", enabled=self.use_amp):
            logits = mdl(**enc).logits.float()
        if logits.shape[-1] == 1:
            return float(torch.sigmoid(logits.squeeze()).item())
        return float(torch.softmax(logits, dim=-1)[0, 1].item())

    def _predict_url(self, raw_url: str) -> float:
        norm = normalize_url(raw_url)
        if self._url_pipe is not None:
            return float(self._url_pipe.predict_proba([norm])[0, 1])
        return self._predict_hf("url", norm, 64)

    def _get_vision(self) -> tuple[torch.nn.Module, transforms.Compose]:
        if self._vision_model is None:
            ckpt = torch.load(_resolve_path(self.cfg["checkpoints"]["vision"]), map_location="cpu", weights_only=False)
            mdl = timm.create_model(ckpt["arch"], pretrained=False, num_classes=1)
            mdl.load_state_dict(ckpt["state_dict"])
            self._vision_model = mdl.to(self.device).eval()
            img_size = int(ckpt.get("img_size", 224))
            self._vision_tf = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ])
        return self._vision_model, self._vision_tf  # type: ignore[return-value]

    @torch.inference_mode()
    def _predict_vision(self, image_bytes: bytes) -> float:
        mdl, tf = self._get_vision()
        with Image.open(io.BytesIO(image_bytes)) as im:
            x = tf(im.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.amp.autocast("cuda", enabled=self.use_amp):
            logit = mdl(x).squeeze()
        return float(torch.sigmoid(logit.float()).item())

    def predict(
        self,
        *,
        text: str | None = None,
        url: str | None = None,
        html: str | None = None,
        screenshot_bytes: bytes | None = None,
        live_rdap: bool = False,
        tls_error: bool = False,
        page_title: str = "",
    ) -> dict[str, Any]:
        t_total = time.perf_counter()

        # Run network-bound RDAP/WHOIS & HTML signal checks OUTSIDE the GPU lock
        dom_sig = analyze_domain_signals(
            url,
            html,
            live_rdap=live_rdap,
            tls_error=tls_error,
            page_title=page_title,
        )

        cals = self.cfg["platt_calibrators"]
        scores: dict[str, dict[str, float]] = {}

        with self._lock:
            t_gpu = time.perf_counter()
            if text and text.strip():
                raw = self._predict_hf("text", text.strip(), 256)
                scores["text"] = {"raw": round(raw, 4), "calibrated": round(_apply_platt(raw, cals["text"]), 4)}

            if url and url.strip():
                raw = self._predict_url(url)
                scores["url"] = {"raw": round(raw, 4), "calibrated": round(_apply_platt(raw, cals["url"]), 4)}

            if html and html.strip():
                pruned = prepare_html_for_codebert(html)
                raw_cb = self._predict_hf("html_neural", pruned, 256)
                scores["html_neural"] = {"raw": round(raw_cb, 4), "calibrated": round(_apply_platt(raw_cb, cals["html_neural"]), 4)}

                feats = np.asarray([extract_html_features(html, url or "")], dtype=np.float32)
                raw_dom = float(self._lgbm_dom.predict_proba(feats)[0, 1])
                scores["html_dom"] = {"raw": round(raw_dom, 4), "calibrated": round(_apply_platt(raw_dom, cals["html_dom"]), 4)}

            if screenshot_bytes:
                raw_vis = self._predict_vision(screenshot_bytes)
                scores["vision"] = {"raw": round(raw_vis, 4), "calibrated": round(_apply_platt(raw_vis, cals["vision"]), 4)}

            gpu_latency_ms = round((time.perf_counter() - t_gpu) * 1000.0, 1)

        if not scores:
            raise ValueError("Provide at least one modality: text, url, html, or screenshot_bytes.")

        present = set(scores.keys())
        if present == {"url", "html_neural", "html_dom"}:
            X = np.array([[_prob_to_logit(scores["url"]["calibrated"]), _prob_to_logit(scores["html_neural"]["calibrated"]), _prob_to_logit(scores["html_dom"]["calibrated"])]])
            raw_model_prob = float(self._meta_web.predict_proba(X)[0, 1])
            threshold = float(self.cfg["track_a_web_meta"]["val_optimal_threshold"])
            fusion_mode = "track_a_meta_web"
        elif present == {"url", "vision"}:
            X = np.array([[_prob_to_logit(scores["url"]["calibrated"]), _prob_to_logit(scores["vision"]["calibrated"])]])
            raw_model_prob = float(self._meta_vis.predict_proba(X)[0, 1])
            threshold = float(self.cfg["track_b_vision_meta"]["val_optimal_threshold"])
            fusion_mode = "track_b_meta_vision"
        elif {"url", "html_neural", "html_dom"}.issubset(present):
            X = np.array([[_prob_to_logit(scores["url"]["calibrated"]), _prob_to_logit(scores["html_neural"]["calibrated"]), _prob_to_logit(scores["html_dom"]["calibrated"])]])
            p_web = float(self._meta_web.predict_proba(X)[0, 1])
            num = 1.6 * _prob_to_logit(p_web)
            den = 1.6
            if "vision" in present:
                num += 0.45 * _prob_to_logit(scores["vision"]["calibrated"])
                den += 0.45
            if "text" in present:
                num += 1.2 * _prob_to_logit(scores["text"]["calibrated"])
                den += 1.2
            raw_model_prob = _sigmoid(num / den)
            threshold = float(self.cfg["track_a_web_meta"]["val_optimal_threshold"])
            fusion_mode = "track_a_plus_multimodal"
        else:
            weights = {"text": 1.2, "url": 1.0, "html_neural": 1.3, "html_dom": 0.9, "vision": 0.8}
            num = sum(weights[k] * _prob_to_logit(scores[k]["calibrated"]) for k in scores)
            den = sum(weights[k] for k in scores)
            raw_model_prob = _sigmoid(num / den)
            threshold = float(self.cfg["vision_standalone_val_threshold"]) if present == {"vision"} else 0.55
            fusion_mode = "weighted_log_odds"

        fused_logit = _prob_to_logit(raw_model_prob)

        # Cross-brain disagreement guard: avoid a lone HTML neural spike forcing HIGH RISK
        if {"url", "html_neural", "html_dom", "vision"}.issubset(present):
            others_mean = float(np.mean([
                scores["url"]["calibrated"],
                scores["html_dom"]["calibrated"],
                scores["vision"]["calibrated"],
            ]))
            if (
                scores["html_neural"]["calibrated"] >= 0.80
                and others_mean < 0.35
                and not dom_sig.get("external_form_action")
                and not dom_sig.get("brand_mismatch")
                and not dom_sig.get("tls_error")
            ):
                fused_logit -= 1.0
                dom_sig["notes"].append("cross_brain_disagreement_dampened")

        if dom_sig["logit_adjustment"] != 0.0:
            fused_logit += dom_sig["logit_adjustment"]

        fused_prob = _sigmoid(fused_logit)

        high_thr = max(round(threshold + 0.25, 3), 0.75)
        if fused_prob >= high_thr:
            verdict, risk_tier = "PHISHING", "HIGH"
        elif fused_prob >= threshold:
            verdict, risk_tier = "SUSPICIOUS", "MEDIUM"
        else:
            verdict, risk_tier = "LEGITIMATE", "LOW"

        risk_summary = _build_risk_summary(verdict, scores, dom_sig)
        total_latency_ms = round((time.perf_counter() - t_total) * 1000.0, 1)

        return {
            "verdict": verdict,
            "risk_tier": risk_tier,
            "phishing_probability": round(fused_prob, 4),
            "raw_model_probability": round(raw_model_prob, 4),
            "threshold_used": round(threshold, 3),
            "fusion_mode": fusion_mode,
            "modalities_used": sorted(present),
            "per_brain_scores": scores,
            "domain_signals": dom_sig,
            "risk_summary": risk_summary,
            "latency_ms": gpu_latency_ms,
            "total_latency_ms": total_latency_ms,
            "device": str(self.device),
        }
