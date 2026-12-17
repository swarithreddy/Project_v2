"""Milestone 7C: FastAPI backend with /scan, /scan-url, /random-sample, and built-in dashboard."""

from __future__ import annotations

import base64
import io
import random
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel

from inference.live_fetcher import fetch_url_artifacts
from inference.phishguard_engine import PhishGuardEngine

app = FastAPI(title="PhishGuard Hybrid AI", version="1.2.0")
STATIC_INDEX = Path(__file__).parent / "static" / "index.html"
_engine: PhishGuardEngine | None = None
_sample_cache: dict[str, pd.DataFrame] = {}


def get_engine() -> PhishGuardEngine:
    global _engine
    if _engine is None:
        _engine = PhishGuardEngine()
    return _engine


def _get_split(name: str) -> pd.DataFrame:
    if name not in _sample_cache:
        if name == "web":
            _sample_cache[name] = pd.read_parquet(
                "datasets/processed/web/test.parquet", columns=["url", "label", "full_html"]
            )
        elif name == "text":
            _sample_cache[name] = pd.read_csv("datasets/processed/text/test.csv")
        elif name == "vision":
            _sample_cache[name] = pd.read_csv("datasets/processed/vision/test.csv")
        else:
            raise ValueError(f"Unknown split: {name}")
    return _sample_cache[name]


def _encode_image_file(path_str: str) -> tuple[str, str]:
    raw_bytes = Path(path_str).read_bytes()
    full_b64 = base64.b64encode(raw_bytes).decode("ascii")
    with Image.open(io.BytesIO(raw_bytes)) as im:
        thumb = im.convert("RGB").resize((640, 360), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        thumb.save(buf, format="JPEG", quality=80)
        preview_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return full_b64, preview_b64


class ScanRequest(BaseModel):
    text: str | None = None
    url: str | None = None
    html: str | None = None
    screenshot_b64: str | None = None


class LiveUrlRequest(BaseModel):
    url: str
    text: str | None = None


@app.get("/")
def dashboard() -> FileResponse:
    return FileResponse(STATIC_INDEX)


@app.get("/health")
def health() -> dict[str, Any]:
    eng = get_engine()
    return {"status": "ok", "device": str(eng.device), "fusion_config": "loaded"}


@app.get("/random-sample")
def random_sample(
    modality: str = Query("web", pattern="^(web|vision|text|all)$"),
    label: str = Query("any", pattern="^(any|phishing|legitimate)$"),
) -> dict[str, Any]:
    try:
        target_lbl = None if label == "any" else (1 if label == "phishing" else 0)

        def pick_row(df: pd.DataFrame, lbl: int | None) -> pd.Series:
            sub = df if lbl is None else df[df["label"] == lbl]
            if sub.empty:
                raise ValueError("No matching rows in dataset split.")
            return sub.iloc[random.randrange(len(sub))]

        if modality == "web":
            row = pick_row(_get_split("web"), target_lbl)
            gt = "PHISHING" if int(row["label"]) == 1 else "LEGITIMATE"
            return {
                "source": "Phish360 Held-Out Test (URL + HTML)",
                "ground_truth": gt,
                "text": None,
                "url": str(row["url"]),
                "html": str(row["full_html"]),
                "screenshot_b64": None,
                "preview_b64": None,
            }

        if modality == "text":
            row = pick_row(_get_split("text"), target_lbl)
            gt = "PHISHING" if int(row["label"]) == 1 else "LEGITIMATE"
            return {
                "source": "Text Held-Out Test (Email/SMS)",
                "ground_truth": gt,
                "text": str(row["text"]),
                "url": None,
                "html": None,
                "screenshot_b64": None,
                "preview_b64": None,
            }

        if modality == "vision":
            df_v = _get_split("vision")
            df_v = df_v[df_v["url"].notna()]
            row = pick_row(df_v, target_lbl)
            gt = "PHISHING" if int(row["label"]) == 1 else "LEGITIMATE"
            full_b64, prev_b64 = _encode_image_file(str(row["local_path"]))
            return {
                "source": f"HF Vision Held-Out Test ({row.get('page_type_clean', 'page')})",
                "ground_truth": gt,
                "text": None,
                "url": str(row["url"]),
                "html": None,
                "screenshot_b64": full_b64,
                "preview_b64": prev_b64,
            }

        # modality == "all": pick same class across Text, Phish360 Web, and Vision
        chosen_lbl = target_lbl if target_lbl is not None else random.choice([0, 1])
        gt = "PHISHING" if chosen_lbl == 1 else "LEGITIMATE"
        r_txt = pick_row(_get_split("text"), chosen_lbl)
        r_web = pick_row(_get_split("web"), chosen_lbl)
        r_vis = pick_row(_get_split("vision"), chosen_lbl)
        full_b64, prev_b64 = _encode_image_file(str(r_vis["local_path"]))
        return {
            "source": "Combined Held-Out Test (Text + Phish360 + Vision)",
            "ground_truth": gt,
            "text": str(r_txt["text"]),
            "url": str(r_web["url"]),
            "html": str(r_web["full_html"]),
            "screenshot_b64": full_b64,
            "preview_b64": prev_b64,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load sample: {exc}") from exc


@app.post("/scan")
def scan(req: ScanRequest) -> dict[str, Any]:
    try:
        img_bytes = base64.b64decode(req.screenshot_b64) if req.screenshot_b64 else None
        return get_engine().predict(
            text=req.text,
            url=req.url,
            html=req.html,
            screenshot_bytes=img_bytes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/scan-url")
def scan_url(req: LiveUrlRequest) -> dict[str, Any]:
    try:
        art = fetch_url_artifacts(req.url)
        result = get_engine().predict(
            text=req.text,
            url=art["final_url"],
            html=art["html"],
            screenshot_bytes=art["screenshot_bytes"],
        )
        result["captured_meta"] = {
            "final_url": art["final_url"],
            "page_title": art["title"],
            "html_chars": len(art["html"]),
            "preview_b64": art["preview_b64"],
        }
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Live capture failed: {exc}") from exc
