"""Milestone 6B: FastAPI backend for PhishGuard Hybrid AI."""

from __future__ import annotations

import base64
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from inference.phishguard_engine import PhishGuardEngine

app = FastAPI(title="PhishGuard Hybrid AI", version="1.0.0")
_engine: PhishGuardEngine | None = None


def get_engine() -> PhishGuardEngine:
    global _engine
    if _engine is None:
        _engine = PhishGuardEngine()
    return _engine


class ScanRequest(BaseModel):
    text: str | None = None
    url: str | None = None
    html: str | None = None
    screenshot_b64: str | None = None


@app.get("/health")
def health() -> dict[str, Any]:
    eng = get_engine()
    return {"status": "ok", "device": str(eng.device), "fusion_config": "loaded"}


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
