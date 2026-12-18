"""SSRF-safe headless Chromium fetcher with hop-level redirect blocking and TLS error reporting."""

from __future__ import annotations

import base64
import io
import ipaddress
import logging
import socket
import threading
from typing import Any
from urllib.parse import urlparse

from PIL import Image
from playwright.sync_api import sync_playwright

logger = logging.getLogger("phishguard.fetcher")
_BROWSER_SEM = threading.Semaphore(2)
_ALLOWED_SCHEMES = ("http", "https")
_INLINE_SCHEMES = ("data:", "blob:", "about:")


def _assert_public_host(host: str, dns_cache: dict[str, bool] | None = None) -> None:
    h = (host or "").strip().lower().strip("[]")
    if not h or h in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
        raise ValueError("Scanning localhost or loopback addresses is blocked.")

    if dns_cache is not None and h in dns_cache:
        if not dns_cache[h]:
            raise ValueError(f"Blocked non-public host '{h}' for safety.")
        return

    try:
        infos = socket.getaddrinfo(h, None)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve hostname '{h}'.") from exc

    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            if dns_cache is not None:
                dns_cache[h] = False
            raise ValueError(f"Blocked non-public IP address ({ip}) for safety.")

    if dns_cache is not None:
        dns_cache[h] = True


def validate_public_url(raw_url: str, dns_cache: dict[str, bool] | None = None) -> str:
    url = (raw_url or "").strip()
    if not url:
        raise ValueError("URL cannot be empty.")
    if "://" not in url:
        url = "https://" + url
    parsed = urlparse(url)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES or not parsed.hostname:
        raise ValueError("Only valid http:// or https:// URLs are allowed.")
    _assert_public_host(parsed.hostname, dns_cache=dns_cache)
    return url


def _capture_once(url: str, timeout_ms: int, ignore_https_errors: bool, dns_cache: dict[str, bool]) -> dict[str, Any]:
    ssrf_violation: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1920, "height": 1080},
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
            ignore_https_errors=ignore_https_errors,
        )

        def _guard_route(route: Any) -> None:
            req_url = route.request.url
            if req_url.startswith(_INLINE_SCHEMES):
                route.continue_()
                return
            try:
                parsed = urlparse(req_url)
                if parsed.scheme.lower() not in _ALLOWED_SCHEMES or not parsed.hostname:
                    raise ValueError(f"Blocked disallowed URL scheme: {parsed.scheme}")
                _assert_public_host(parsed.hostname, dns_cache=dns_cache)
                route.continue_()
            except ValueError as exc:
                if route.request.is_navigation_request():
                    ssrf_violation.append(str(exc))
                route.abort("blockedbyclient")

        context.route("**/*", _guard_route)
        page = context.new_page()
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            try:
                page.wait_for_load_state("networkidle", timeout=4000)
            except Exception as exc:
                logger.debug("networkidle wait timed out for %s: %s", url, exc)
            page.wait_for_timeout(700)

            if ssrf_violation:
                raise ValueError(f"Redirect blocked by SSRF guard: {ssrf_violation[0]}")

            final_url = page.url
            validate_public_url(final_url, dns_cache=dns_cache)
            title = page.title() or ""
            html = page.content()
            png_bytes = page.screenshot(type="png", full_page=False)
        finally:
            context.close()
            browser.close()

    return {"final_url": final_url, "title": title, "html": html, "png_bytes": png_bytes}


def fetch_url_artifacts(raw_url: str, timeout_ms: int = 15000) -> dict[str, Any]:
    """Load a public URL in headless Chromium with redirect SSRF protection and TLS verification."""
    dns_cache: dict[str, bool] = {}
    url = validate_public_url(raw_url, dns_cache=dns_cache)

    tls_error = False
    with _BROWSER_SEM:
        try:
            cap = _capture_once(url, timeout_ms=timeout_ms, ignore_https_errors=False, dns_cache=dns_cache)
        except Exception as exc:
            msg = str(exc)
            if "ERR_CERT_" in msg or "SSL_ERROR" in msg or "CERT_" in msg:
                logger.warning("TLS validation failed for %s (%s); retrying with warning flag.", url, msg)
                tls_error = True
                cap = _capture_once(url, timeout_ms=timeout_ms, ignore_https_errors=True, dns_cache=dns_cache)
            else:
                raise

    with Image.open(io.BytesIO(cap["png_bytes"])) as im:
        thumb = im.convert("RGB").resize((640, 360), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        thumb.save(buf, format="JPEG", quality=80)
        preview_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    return {
        "final_url": cap["final_url"],
        "title": cap["title"],
        "html": cap["html"],
        "screenshot_bytes": cap["png_bytes"],
        "preview_b64": preview_b64,
        "tls_error": tls_error,
    }
