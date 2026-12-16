"""Deterministic lexical URL feature extractor for Brain 2 (URL Intelligence).
No HTML/page features are used; unavailable OSINT fields remain NaN.
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from urllib.parse import parse_qs, urlsplit

import numpy as np
import tldextract

EXTRACTOR = tldextract.TLDExtract(cache_dir="datasets/raw/url/.tld_cache")

SUSPICIOUS_TOKENS = (
    "login", "verify", "secure", "account", "update", "confirm", "banking",
    "signin", "wallet", "password", "auth", "support", "billing", "paypal",
    "microsoft", "apple", "amazon", "google", "netflix", "chase", "dhl",
)
HIGH_RISK_TLDS = {
    "xyz", "top", "gq", "tk", "ml", "cf", "ga", "ru", "cn", "pw", "cc",
    "click", "work", "vip", "buzz", "loan", "shop", "online", "site", "club",
}
SHORTENER_DOMAINS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "cutt.ly", "rb.gy",
}

FEATURE_NAMES = [
    "url_length",
    "host_length",
    "domain_length",
    "subdomain_length",
    "tld_length",
    "path_length",
    "query_length",
    "fragment_length",
    "is_https",
    "has_www",
    "is_ip_literal",
    "is_punycode",
    "is_high_risk_tld",
    "is_shortener",
    "dot_count",
    "hyphen_count",
    "underscore_count",
    "slash_count",
    "at_count",
    "qmark_count",
    "equal_count",
    "amp_count",
    "percent_count",
    "subdomain_count",
    "query_param_count",
    "digit_count",
    "digit_ratio",
    "letter_ratio",
    "special_char_ratio",
    "host_digit_ratio",
    "host_hyphen_count",
    "url_entropy",
    "host_entropy",
    "suspicious_token_count",
    "max_token_length",
]


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _is_ip(host: str) -> int:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return 1
    except ValueError:
        return 0


def extract_url_features(url: str) -> list[float]:
    raw = str(url).strip()
    low = raw.lower()
    parts = urlsplit(raw if "://" in raw else f"http://{raw}")
    host = (parts.hostname or "").lower()
    path = parts.path or ""
    query = parts.query or ""
    fragment = parts.fragment or ""

    ext = EXTRACTOR(raw)
    domain = (ext.domain or "").lower()
    subdomain = (ext.subdomain or "").lower()
    suffix = (ext.suffix or "").lower()
    etld1 = f"{domain}.{suffix}" if domain and suffix else domain

    n = max(len(raw), 1)
    host_n = max(len(host), 1)

    digits = sum(c.isdigit() for c in raw)
    letters = sum(c.isalpha() for c in raw)
    specials = n - digits - letters
    host_digits = sum(c.isdigit() for c in host)

    sub_parts = [p for p in subdomain.split(".") if p and p != "www"]
    tokens = [t for t in re.split(r"[^a-zA-Z0-9]+", low) if t]
    sus_hits = sum(1 for kw in SUSPICIOUS_TOKENS if kw in low)

    return [
        float(len(raw)),
        float(len(host)),
        float(len(domain)),
        float(len(subdomain)),
        float(len(suffix)),
        float(len(path)),
        float(len(query)),
        float(len(fragment)),
        float(parts.scheme.lower() == "https"),
        float(host.startswith("www.")),
        float(_is_ip(host)),
        float("xn--" in host),
        float(suffix.split(".")[-1] in HIGH_RISK_TLDS if suffix else False),
        float(etld1 in SHORTENER_DOMAINS),
        float(raw.count(".")),
        float(raw.count("-")),
        float(raw.count("_")),
        float(path.count("/")),
        float(raw.count("@")),
        float(raw.count("?")),
        float(raw.count("=")),
        float(raw.count("&")),
        float(raw.count("%")),
        float(len(sub_parts)),
        float(len(parse_qs(query, keep_blank_values=True))),
        float(digits),
        float(digits / n),
        float(letters / n),
        float(specials / n),
        float(host_digits / host_n),
        float(host.count("-")),
        float(_shannon_entropy(raw)),
        float(_shannon_entropy(host)),
        float(sus_hits),
        float(max((len(t) for t in tokens), default=0)),
    ]


def extract_url_matrix(urls: list[str] | np.ndarray) -> np.ndarray:
    return np.asarray([extract_url_features(u) for u in urls], dtype=np.float32)
