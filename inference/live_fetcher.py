"""Milestone 7A: SSRF-safe headless Chromium fetcher for live URL HTML + 1920x1080 screenshot capture."""

from __future__ import annotations

import base64
import io
import ipaddress
import socket
from typing import Any
from urllib.parse import urlparse

from PIL import Image
from playwright.sync_api import sync_playwright


def _validate_public_url(raw_url: str) -> str:
    url = raw_url.strip()
    if not url:
        raise ValueError("URL cannot be empty.")
    if "://" not in url:
        url = "https://" + url
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Only valid http:// or https:// URLs are allowed.")

    host = parsed.hostname.lower()
    if host in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("Scanning localhost or loopback addresses is blocked.")

    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve hostname '{host}'.") from exc

    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise ValueError(f"Blocked non-public IP address ({ip}) for safety.")

    return url


def fetch_url_artifacts(raw_url: str, timeout_ms: int = 12000) -> dict[str, Any]:
    """Load a public URL in headless Chromium and return final_url, html, screenshot_bytes, and preview_b64."""
    url = _validate_public_url(raw_url)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1920, "height": 1080},
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
            ignore_https_errors=True,
        )
        page = context.new_page()
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            page.wait_for_timeout(1200)
            final_url = page.url
            title = page.title() or ""
            html = page.content()
            png_bytes = page.screenshot(type="png", full_page=False)
        finally:
            context.close()
            browser.close()

    # Build lightweight JPEG preview for the dashboard UI
    with Image.open(io.BytesIO(png_bytes)) as im:
        thumb = im.convert("RGB").resize((640, 360), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        thumb.save(buf, format="JPEG", quality=80)
        preview_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    return {
        "final_url": final_url,
        "title": title,
        "html": html,
        "screenshot_bytes": png_bytes,
        "preview_b64": preview_b64,
    }
