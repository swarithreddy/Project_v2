"""FastAPI backend for PhishGuard Hybrid AI with payload caps, image validation, and SSRF-safe live scans."""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import logging
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from inference.live_fetcher import fetch_url_artifacts
from inference.phishguard_engine import PROJECT_ROOT, PhishGuardEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("phishguard.api")

Image.MAX_IMAGE_PIXELS = 25_000_000
MAX_IMAGE_BYTES = 8 * 1024 * 1024

app = FastAPI(title="PhishGuard Hybrid AI", version="2.1.0")
STATIC_DIR = PROJECT_ROOT / "api" / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_engine: PhishGuardEngine | None = None
_sample_cache: dict[str, pd.DataFrame] = {}


def get_engine() -> PhishGuardEngine:
    global _engine
    if _engine is None:
        _engine = PhishGuardEngine()
    return _engine


class ScanRequest(BaseModel):
    text: str | None = Field(default=None, max_length=50_000)
    url: str | None = Field(default=None, max_length=4_096)
    html: str | None = Field(default=None, max_length=2_000_000)
    screenshot_b64: str | None = Field(default=None, max_length=11_000_000)


class LiveUrlRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=4_096)
    text: str | None = Field(default=None, max_length=50_000)


def _decode_and_validate_image(b64_str: str) -> bytes:
    cleaned = b64_str.split(",", 1)[1] if "," in b64_str[:64] else b64_str
    try:
        raw = base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 screenshot payload.") from exc

    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Screenshot exceeds the 8 MB limit.")

    try:
        with Image.open(io.BytesIO(raw)) as im:
            im.verify()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Uploaded screenshot is corrupt or exceeds pixel safety limits.") from exc
    return raw


def _load_cached_df(key: str) -> pd.DataFrame:
    if key not in _sample_cache:
        if key == "web":
            path = PROJECT_ROOT / "datasets" / "processed" / "web" / "test.parquet"
            if not path.exists():
                raise HTTPException(status_code=404, detail="Web test split not found.")
            _sample_cache[key] = pd.read_parquet(path, columns=["url", "label", "full_html"])
        elif key == "vision":
            path = PROJECT_ROOT / "datasets" / "processed" / "vision" / "test.csv"
            if not path.exists():
                raise HTTPException(status_code=404, detail="Vision test split not found.")
            _sample_cache[key] = pd.read_csv(path)
        elif key == "text":
            path = PROJECT_ROOT / "datasets" / "processed" / "text" / "test.csv"
            if not path.exists():
                raise HTTPException(status_code=404, detail="Text test split not found.")
            _sample_cache[key] = pd.read_csv(path)
    return _sample_cache[key]


def _pick_row(df: pd.DataFrame, label: str) -> pd.Series:
    if label == "phishing":
        sub = df[df["label"] == 1]
    elif label == "legitimate":
        sub = df[df["label"] == 0]
    else:
        sub = df
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"No test samples found for label='{label}'.")
    return sub.sample(n=1).iloc[0]


def _read_vision_image(row: pd.Series) -> tuple[str | None, str | None]:
    cache_dir = PROJECT_ROOT / "datasets" / "processed" / "vision" / "cache_256"
    fname = str(row.get("file_name", ""))
    candidates = [
        cache_dir / f"{hashlib.md5(fname.encode('utf-8')).hexdigest()}.jpg",
        Path(str(row.get("local_path", ""))),
    ]
    for p in candidates:
        if p.is_file():
            raw = p.read_bytes()
            with Image.open(io.BytesIO(raw)) as im:
                buf = io.BytesIO()
                im.convert("RGB").resize((640, 360), Image.Resampling.BILINEAR).save(buf, format="JPEG", quality=80)
                preview = base64.b64encode(buf.getvalue()).decode("ascii")
            return base64.b64encode(raw).decode("ascii"), preview
    return None, None


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, Any]:
    eng = get_engine()
    return {
        "status": "ok",
        "device": str(eng.device),
        "url_backend": eng._url_backend,
        "fusion_config_loaded": bool(eng.cfg),
    }


@app.post("/scan")
def scan(req: ScanRequest) -> dict[str, Any]:
    shot_bytes = _decode_and_validate_image(req.screenshot_b64) if req.screenshot_b64 else None
    try:
        return get_engine().predict(
            text=req.text,
            url=req.url,
            html=req.html,
            screenshot_bytes=shot_bytes,
            live_rdap=False,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Manual /scan failed")
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc


@app.post("/scan-url")
def scan_url(req: LiveUrlRequest) -> dict[str, Any]:
    try:
        art = fetch_url_artifacts(req.url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.warning("Live URL capture failed for %s: %s", req.url, exc)
        raise HTTPException(status_code=502, detail=f"Live URL capture failed: {exc}") from exc

    try:
        res = get_engine().predict(
            text=req.text,
            url=art["final_url"],
            html=art["html"],
            screenshot_bytes=art["screenshot_bytes"],
            live_rdap=True,
            tls_error=bool(art.get("tls_error", False)),
            page_title=art.get("title", ""),
        )
    except Exception as exc:
        logger.exception("Live /scan-url inference failed")
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

    res["captured_meta"] = {
        "final_url": art["final_url"],
        "page_title": art["title"],
        "html_chars": len(art["html"]),
        "tls_error": bool(art.get("tls_error", False)),
        "preview_b64": art["preview_b64"],
    }
    return res


@app.get("/random-sample")
def random_sample(
    modality: Literal["web", "vision", "text", "all"] = Query("web"),
    label: Literal["any", "phishing", "legitimate"] = Query("any"),
) -> dict[str, Any]:
    if modality == "web":
        row = _pick_row(_load_cached_df("web"), label)
        gt = "PHISHING" if int(row["label"]) == 1 else "LEGITIMATE"
        return {
            "source": "Phish360 Held-Out Test (URL + HTML)",
            "ground_truth": gt,
            "url": str(row["url"]),
            "html": str(row["full_html"])[:250_000],
            "text": None,
            "screenshot_b64": None,
            "preview_b64": None,
        }

    if modality == "vision":
        row = _pick_row(_load_cached_df("vision"), label)
        gt = "PHISHING" if int(row["label"]) == 1 else "LEGITIMATE"
        shot_b64, prev_b64 = _read_vision_image(row)
        return {
            "source": "HF Vision Held-Out Test (URL + Screenshot)",
            "ground_truth": gt,
            "url": str(row["url"]) if pd.notna(row.get("url")) else None,
            "html": None,
            "text": None,
            "screenshot_b64": shot_b64,
            "preview_b64": prev_b64,
        }

    if modality == "text":
        df = _load_cached_df("text")
        tcol = next((c for c in df.columns if c.lower() in ("text", "body", "message", "email", "content")), df.columns[0])
        row = _pick_row(df, label)
        gt = "PHISHING" if int(row["label"]) == 1 else "LEGITIMATE"
        return {
            "source": "Email/SMS Held-Out Test (Text)",
            "ground_truth": gt,
            "url": None,
            "html": None,
            "text": str(row[tcol])[:10_000],
            "screenshot_b64": None,
            "preview_b64": None,
        }

    # modality == "all": pair same-class held-out samples across all 4 brains
    chosen_lbl = label if label != "any" else ("phishing" if pd.Series([0, 1]).sample(1).iloc[0] == 1 else "legitimate")
    w_row = _pick_row(_load_cached_df("web"), chosen_lbl)
    v_row = _pick_row(_load_cached_df("vision"), chosen_lbl)
    t_df = _load_cached_df("text")
    tcol = next((c for c in t_df.columns if c.lower() in ("text", "body", "message", "email", "content")), t_df.columns[0])
    t_row = _pick_row(t_df, chosen_lbl)
    shot_b64, prev_b64 = _read_vision_image(v_row)
    return {
        "source": "Synthetic 4-Brain Held-Out Mix (Same-Class)",
        "ground_truth": chosen_lbl.upper(),
        "text": str(t_row[tcol])[:10_000],
        "url": str(w_row["url"]),
        "html": str(w_row["full_html"])[:250_000],
        "screenshot_b64": shot_b64,
        "preview_b64": prev_b64,
    }
