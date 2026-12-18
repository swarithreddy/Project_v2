"""Domain reputation, form-exfiltration, TLS, and brand-domain mismatch signals."""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

import requests

try:
    import tldextract
    _TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())
except Exception:
    _TLD_EXTRACTOR = None

try:
    import whois as _whois
except Exception:
    _whois = None

logger = logging.getLogger("phishguard.domain_intel")

RESTRICTED_TRUSTED_TLDS = (
    ".gov.in", ".nic.in", ".ac.in", ".edu.in", ".res.in",
    ".bank.in", ".fin.in", ".bank",
    ".gov", ".edu", ".mil", ".ac.uk", ".gov.uk",
)
_SECOND_LEVEL_CC = ("ac", "co", "gov", "nic", "edu", "org", "res", "net", "bank", "fin", "com")
_FORM_ACTION_RE = re.compile(r'<form\b[^>]*\baction\s*=\s*["\']((?:https?:)?//[^"\']+)["\']', re.IGNORECASE)
_JS_EXFIL_RE = re.compile(
    r'(?:fetch|axios\.post|\.open\s*\(\s*["\']POST["\']\s*,)\s*\(\s*["\']((?:https?:)?//[^"\']+)["\']',
    re.IGNORECASE,
)
_PW_INPUT_RE = re.compile(r'type\s*=\s*["\']?password', re.IGNORECASE)

# High-value targeted brands -> legitimate registrable domains
_BRAND_DOMAINS: dict[str, tuple[str, ...]] = {
    "paypal": ("paypal.com", "paypal.me"),
    "microsoft": ("microsoft.com", "live.com", "office.com", "microsoftonline.com", "outlook.com"),
    "google": ("google.com", "googleapis.com", "youtube.com", "gmail.com"),
    "apple": ("apple.com", "icloud.com"),
    "amazon": ("amazon.com", "amazon.in", "amazon.co.uk", "aws.amazon.com"),
    "netflix": ("netflix.com",),
    "facebook": ("facebook.com", "meta.com", "fb.com"),
    "instagram": ("instagram.com",),
    "hdfc bank": ("hdfcbank.com", "hdfc.bank.in"),
    "icici bank": ("icicibank.com", "icici.bank.in"),
    "state bank of india": ("sbi.co.in", "onlinesbi.sbi", "sbi.bank.in"),
    "yono sbi": ("sbi.co.in", "onlinesbi.sbi", "sbi.bank.in"),
    "kotak": ("kotak.com", "kotak.bank.in"),
}

# TTL cache: domain -> (age_days_or_None, expires_monotonic)
_AGE_CACHE: dict[str, tuple[int | None, float]] = {}


def registrable_domain(host: str) -> str:
    h = (host or "").lower().strip().strip(".")
    if not h:
        return ""
    for suffix in ("bank.in", "fin.in"):
        if h == suffix:
            return suffix
        if h.endswith("." + suffix):
            prefix = h[: -(len(suffix) + 1)].split(".")[-1]
            return f"{prefix}.{suffix}"
    if _TLD_EXTRACTOR is not None:
        ext = _TLD_EXTRACTOR(h)
        if ext.domain and ext.suffix:
            return f"{ext.domain}.{ext.suffix}"
    parts = h.split(".")
    if len(parts) <= 2:
        return ".".join(parts)
    if parts[-2] in _SECOND_LEVEL_CC and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _lookup_domain_age_days(domain: str) -> int | None:
    now = time.monotonic()
    cached = _AGE_CACHE.get(domain)
    if cached and cached[1] > now:
        return cached[0]

    age_days: int | None = None
    try:
        r = requests.get(f"https://rdap.org/domain/{domain}", timeout=2.5)
        if r.status_code == 200:
            for ev in r.json().get("events", []):
                if ev.get("eventAction") == "registration" and ev.get("eventDate"):
                    raw_dt = ev["eventDate"].replace("Z", "+00:00")
                    reg_dt = datetime.fromisoformat(raw_dt)
                    if reg_dt.tzinfo is None:
                        reg_dt = reg_dt.replace(tzinfo=timezone.utc)
                    age_days = max(0, (datetime.now(timezone.utc) - reg_dt).days)
                    break
    except Exception as exc:
        logger.debug("RDAP lookup failed for %s: %s", domain, exc)

    if age_days is None and _whois is not None:
        try:
            w = _whois.whois(domain)
            created = w.creation_date
            if isinstance(created, list):
                created = created[0]
            if isinstance(created, datetime):
                if created.tzinfo is None:
                    created = created.replace(tzinfo=timezone.utc)
                age_days = max(0, (datetime.now(timezone.utc) - created).days)
        except Exception as exc:
            logger.debug("WHOIS fallback failed for %s: %s", domain, exc)

    ttl = 3600.0 if age_days is not None else 300.0
    _AGE_CACHE[domain] = (age_days, now + ttl)
    return age_days


def _extract_host(raw_target: str) -> str:
    t = raw_target.strip()
    if t.startswith("//"):
        t = "https:" + t
    return (urlparse(t).hostname or "").lower()


def analyze_domain_signals(
    url: str | None,
    html: str | None,
    *,
    live_rdap: bool = False,
    tls_error: bool = False,
    page_title: str = "",
) -> dict[str, Any]:
    if not url or not url.strip():
        return {"logit_adjustment": 0.0, "notes": [], "external_form_action": False, "brand_mismatch": None}

    parsed = urlparse(url.strip() if "://" in url else "https://" + url.strip())
    host = (parsed.hostname or "").lower()
    if not host:
        return {"logit_adjustment": 0.0, "notes": [], "external_form_action": False, "brand_mismatch": None}

    reg_dom = registrable_domain(host)
    notes: list[str] = []
    logit_adj = 0.0

    external_form = False
    has_pw = False
    if html:
        sample = html[:300000]
        has_pw = bool(_PW_INPUT_RE.search(sample))
        for action_url in _FORM_ACTION_RE.findall(sample):
            act_host = _extract_host(action_url)
            if act_host and registrable_domain(act_host) != reg_dom:
                external_form = True
                break
        if not external_form and has_pw:
            for js_url in _JS_EXFIL_RE.findall(sample):
                js_host = _extract_host(js_url)
                if js_host and registrable_domain(js_host) != reg_dom:
                    external_form = True
                    break

    brand_mismatch: str | None = None
    title_l = (page_title or "").lower()
    if not title_l and html:
        m = re.search(r"<title[^>]*>(.*?)</title>", html[:50000], re.IGNORECASE | re.DOTALL)
        if m:
            title_l = re.sub(r"\s+", " ", m.group(1)).strip().lower()
    if title_l and (has_pw or "login" in title_l or "sign in" in title_l or "verify" in title_l):
        for brand, allowed in _BRAND_DOMAINS.items():
            if brand in title_l and reg_dom not in allowed:
                brand_mismatch = brand
                break

    if tls_error:
        logit_adj += 1.4
        notes.append("invalid_tls_certificate")

    if external_form:
        logit_adj += 1.6
        notes.append("external_form_action_detected")

    if brand_mismatch:
        logit_adj += 2.2
        notes.append(f"brand_domain_mismatch:{brand_mismatch}")

    is_restricted = any(host.endswith(tld) for tld in RESTRICTED_TRUSTED_TLDS)
    if is_restricted and not external_form and not tls_error and not brand_mismatch:
        logit_adj -= 3.6
        notes.append(f"restricted_verified_tld:{reg_dom}")

    age_days = _lookup_domain_age_days(reg_dom) if live_rdap else None
    if age_days is not None:
        if age_days < 30:
            logit_adj += 1.2
            notes.append(f"newly_registered_domain:{age_days}d")
        elif age_days >= 1095 and not external_form and not tls_error and not brand_mismatch:
            logit_adj -= 1.6
            notes.append(f"established_domain:{age_days // 365}y")

    return {
        "registrable_domain": reg_dom,
        "domain_age_days": age_days,
        "external_form_action": external_form,
        "brand_mismatch": brand_mismatch,
        "tls_error": tls_error,
        "logit_adjustment": round(logit_adj, 3),
        "notes": notes,
    }

