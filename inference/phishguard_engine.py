"""Milestone 6A: Unified missing-modality PhishGuard Hybrid AI inference engine (RTX 3050 FP16 safe)."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import timm
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from shared.preprocessing.html_features import extract_html_features, prune_html_for_transformer

CONFIG_PATH = Path("models/fusion/phishguard_fusion_config.json")


def _prob_to_logit(p: float) -> float:
    p_clip = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return float(np.log(p_clip / (1.0 - p_clip)))


def _sigmoid(z: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))))


def _apply_platt(p: float, cal: dict[str, float]) -> float:
    return _sigmoid(cal["a"] * _prob_to_logit(p) + cal["b"])


class PhishGuardEngine:
    """Loads calibrated PhishGuard brains and fuses any available subset of modalities."""

    def __init__(self, config_path: Path = CONFIG_PATH, device: str | None = None) -> None:
        self.cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.use_amp = self.device.type == "cuda"

        self._hf_cache: dict[str, tuple[Any, Any, int]] = {}
        self._lgbm_dom = joblib.load(self.cfg["checkpoints"]["html_dom"])
        self._meta_web = joblib.load("models/fusion/meta_web_url_html.pkl")
        self._meta_vis = joblib.load("models/fusion/meta_url_vision.pkl")
        self._vision_model: torch.nn.Module | None = None
        self._vision_tf: transforms.Compose | None = None

    def _get_hf(self, key: str, default_max_len: int) -> tuple[Any, Any, int]:
        if key not in self._hf_cache:
            model_dir = self.cfg["checkpoints"][key]
            tok = AutoTokenizer.from_pretrained(model_dir)
            mdl = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
            pos_limit = getattr(mdl.config, "max_position_embeddings", default_max_len)
            if getattr(mdl.config, "model_type", "") in ("roberta", "camembert", "xlm-roberta"):
                pos_limit -= 2
            self._hf_cache[key] = (tok, mdl, min(default_max_len, pos_limit))
        return self._hf_cache[key]

    @torch.no_grad()
    def _predict_hf(self, key: str, text: str, default_max_len: int) -> float:
        tok, mdl, max_len = self._get_hf(key, default_max_len)
        enc = tok([text], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.amp.autocast("cuda", enabled=self.use_amp):
            logits = mdl(**enc).logits.float()
        if logits.shape[-1] == 1:
            return float(torch.sigmoid(logits.squeeze()).item())
        return float(torch.softmax(logits, dim=-1)[0, 1].item())

    def _get_vision(self) -> tuple[torch.nn.Module, transforms.Compose]:
        if self._vision_model is None:
            ckpt = torch.load(self.cfg["checkpoints"]["vision"], map_location="cpu", weights_only=False)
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

    @torch.no_grad()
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
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        cals = self.cfg["platt_calibrators"]
        scores: dict[str, dict[str, float]] = {}

        if text and text.strip():
            raw = self._predict_hf("text", text.strip(), 256)
            scores["text"] = {"raw": round(raw, 4), "calibrated": round(_apply_platt(raw, cals["text"]), 4)}

        if url and url.strip():
            raw = self._predict_hf("url", url.strip(), 64)
            scores["url"] = {"raw": round(raw, 4), "calibrated": round(_apply_platt(raw, cals["url"]), 4)}

        if html and html.strip():
            pruned = prune_html_for_transformer(html[:150000])
            raw_cb = self._predict_hf("html_neural", pruned, 256)
            scores["html_neural"] = {"raw": round(raw_cb, 4), "calibrated": round(_apply_platt(raw_cb, cals["html_neural"]), 4)}

            feats = np.asarray([extract_html_features(html, url or "")], dtype=np.float32)
            raw_dom = float(self._lgbm_dom.predict_proba(feats)[0, 1])
            scores["html_dom"] = {"raw": round(raw_dom, 4), "calibrated": round(_apply_platt(raw_dom, cals["html_dom"]), 4)}

        if screenshot_bytes:
            raw_vis = self._predict_vision(screenshot_bytes)
            scores["vision"] = {"raw": round(raw_vis, 4), "calibrated": round(_apply_platt(raw_vis, cals["vision"]), 4)}

        if not scores:
            raise ValueError("Provide at least one modality: text, url, html, or screenshot_bytes.")

        # Route to exact trained meta-learner when available, else calibrated log-odds fusion
        present = set(scores.keys())
        if present == {"url", "html_neural", "html_dom"}:
            X = np.array([[_prob_to_logit(scores["url"]["calibrated"]), _prob_to_logit(scores["html_neural"]["calibrated"]), _prob_to_logit(scores["html_dom"]["calibrated"])]])
            fused_prob = float(self._meta_web.predict_proba(X)[0, 1])
            threshold = float(self.cfg["track_a_web_meta"]["val_optimal_threshold"])
            fusion_mode = "track_a_meta_web"
        elif present == {"url", "vision"}:
            X = np.array([[_prob_to_logit(scores["url"]["calibrated"]), _prob_to_logit(scores["vision"]["calibrated"])]])
            fused_prob = float(self._meta_vis.predict_proba(X)[0, 1])
            threshold = float(self.cfg["track_b_vision_meta"]["val_optimal_threshold"])
            fusion_mode = "track_b_meta_vision"
        else:
            # Missing-modality-aware reliability-weighted log-odds fusion
            weights = {"text": 1.2, "url": 0.8, "html_neural": 1.3, "html_dom": 0.9, "vision": 0.9}
            num = sum(weights[k] * _prob_to_logit(scores[k]["calibrated"]) for k in scores)
            den = sum(weights[k] for k in scores)
            fused_prob = _sigmoid(num / den)
            threshold = float(self.cfg["vision_standalone_val_threshold"]) if present == {"vision"} else 0.5
            fusion_mode = "weighted_log_odds"

        verdict = "PHISHING" if fused_prob >= threshold else "LEGITIMATE"
        risk_tier = "HIGH" if fused_prob >= max(threshold, 0.75) else ("MEDIUM" if fused_prob >= threshold else "LOW")
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "verdict": verdict,
            "risk_tier": risk_tier,
            "phishing_probability": round(fused_prob, 4),
            "threshold_used": round(threshold, 3),
            "fusion_mode": fusion_mode,
            "modalities_used": sorted(present),
            "per_brain_scores": scores,
            "latency_ms": latency_ms,
            "device": str(self.device),
        }
