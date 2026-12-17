"""Deterministic DOM structural extractor & security-focused HTML pruner for Brain 4 (HTML Code AI)."""

from __future__ import annotations

import math
import re
from urllib.parse import urlsplit

import numpy as np
import tldextract
from lxml import html as lxml_html

EXTRACTOR = tldextract.TLDExtract(cache_dir="datasets/raw/url/.tld_cache")

FEATURE_NAMES = [
    "html_char_len_log1p",
    "html_line_count_log1p",
    "total_tag_count_log1p",
    "text_to_html_ratio",
    "has_title",
    "title_len",
    "meta_count",
    "form_count",
    "external_form_action_count",
    "empty_or_js_form_action_count",
    "input_count",
    "password_input_count",
    "hidden_input_count",
    "email_or_text_input_count",
    "submit_button_count",
    "iframe_count",
    "hidden_iframe_count",
    "script_count",
    "external_script_count",
    "inline_script_chars_log1p",
    "obfuscated_js_hits",
    "anchor_count",
    "empty_anchor_ratio",
    "external_anchor_ratio",
    "img_count",
    "css_link_count",
    "favicon_external",
    "has_copyright_symbol",
]

OBFUSCATION_RE = re.compile(
    r"(eval\s*\(|atob\s*\(|fromCharCode|unescape\s*\(|document\.write\s*\(|window\.location|oncontextmenu|disable.*right)",
    re.IGNORECASE,
)


def _etld1(url: str) -> str:
    ext = EXTRACTOR(str(url or ""))
    if ext.domain and ext.suffix:
        return f"{ext.domain}.{ext.suffix}".lower()
    return (ext.domain or urlsplit(str(url or "")).netloc or "").lower()


def _is_external_href(href: str, page_etld1: str) -> bool:
    h = (href or "").strip()
    if not h or h.startswith(("#", "/", "javascript:", "mailto:", "tel:")):
        return False
    if h.startswith("//"):
        h = "http:" + h
    if "://" not in h:
        return False
    target = _etld1(h)
    return bool(target and page_etld1 and target != page_etld1)


def extract_html_features(raw_html: str, page_url: str = "") -> list[float]:
    s = str(raw_html or "")
    n_chars = len(s)
    n_lines = s.count("\n") + 1
    page_dom = _etld1(page_url)

    try:
        doc = lxml_html.fromstring(s) if n_chars > 0 else None
    except Exception:
        doc = None

    if doc is None:
        return [math.log1p(n_chars), math.log1p(n_lines)] + [0.0] * (len(FEATURE_NAMES) - 2)

    all_els = list(doc.iter())
    total_tags = len(all_els)
    visible_text = " ".join(doc.xpath("//body//text()[not(parent::script or parent::style)]"))
    text_ratio = len(visible_text) / max(n_chars, 1)

    titles = doc.xpath("//title/text()")
    title_str = titles[0].strip() if titles else ""
    meta_count = len(doc.xpath("//meta"))

    forms = doc.xpath("//form")
    ext_form, empty_form = 0, 0
    for f in forms:
        act = (f.get("action") or "").strip().lower()
        if not act or act in ("#", "javascript:void(0)", "javascript:;"):
            empty_form += 1
        elif _is_external_href(act, page_dom):
            ext_form += 1

    inputs = doc.xpath("//input")
    pw_in = sum(1 for i in inputs if (i.get("type") or "").lower() == "password")
    hid_in = sum(1 for i in inputs if (i.get("type") or "").lower() == "hidden")
    txt_in = sum(1 for i in inputs if (i.get("type") or "text").lower() in ("text", "email", "tel"))
    submit_btns = len(doc.xpath("//button[@type='submit'] | //input[@type='submit'] | //button"))

    iframes = doc.xpath("//iframe")
    hid_iframes = sum(
        1 for fr in iframes
        if "display:none" in (fr.get("style") or "").replace(" ", "").lower()
        or (fr.get("width") in ("0", "1") and fr.get("height") in ("0", "1"))
    )

    scripts = doc.xpath("//script")
    ext_scripts = sum(1 for sc in scripts if _is_external_href(sc.get("src") or "", page_dom))
    inline_js = "\n".join((sc.text or "") for sc in scripts if not sc.get("src"))
    obf_hits = len(OBFUSCATION_RE.findall(inline_js[:20000]))

    anchors = doc.xpath("//a")
    n_anchors = len(anchors)
    empty_a = sum(1 for a in anchors if (a.get("href") or "").strip().lower() in ("", "#", "javascript:void(0)", "javascript:;"))
    ext_a = sum(1 for a in anchors if _is_external_href(a.get("href") or "", page_dom))

    img_count = len(doc.xpath("//img"))
    css_links = len(doc.xpath("//link[contains(translate(@rel,'ABCDEFGHIJKLMNOPQRSTUVWXYZ','abcdefghijklmnopqrstuvwxyz'),'stylesheet')]"))
    icons = doc.xpath("//link[contains(translate(@rel,'ABCDEFGHIJKLMNOPQRSTUVWXYZ','abcdefghijklmnopqrstuvwxyz'),'icon')]")
    fav_ext = int(any(_is_external_href(ic.get("href") or "", page_dom) for ic in icons))
    has_copy = int(("©" in s) or ("&copy;" in s.lower()) or ("copyright" in s.lower()))

    return [
        math.log1p(n_chars),
        math.log1p(n_lines),
        math.log1p(total_tags),
        float(min(text_ratio, 1.0)),
        float(bool(title_str)),
        float(min(len(title_str), 200)),
        float(meta_count),
        float(len(forms)),
        float(ext_form),
        float(empty_form),
        float(len(inputs)),
        float(pw_in),
        float(hid_in),
        float(txt_in),
        float(submit_btns),
        float(len(iframes)),
        float(hid_iframes),
        float(len(scripts)),
        float(ext_scripts),
        math.log1p(len(inline_js)),
        float(obf_hits),
        float(n_anchors),
        float(empty_a / n_anchors) if n_anchors else 0.0,
        float(ext_a / n_anchors) if n_anchors else 0.0,
        float(img_count),
        float(css_links),
        float(fav_ext),
        float(has_copy),
    ]


def extract_html_matrix(html_list: list[str], url_list: list[str]) -> np.ndarray:
    return np.asarray([extract_html_features(h, u) for h, u in zip(html_list, url_list)], dtype=np.float32)


def prune_html_for_transformer(raw_html: str, max_chars: int = 2400) -> str:
    """Retain security-relevant DOM tags (title, forms, inputs, links, iframes, script cues) within transformer token budget."""
    s = str(raw_html or "")
    try:
        doc = lxml_html.fromstring(s)
    except Exception:
        return re.sub(r"\s+", " ", s)[:max_chars]

    parts: list[str] = []
    titles = doc.xpath("//title/text()")
    if titles:
        parts.append(f"<title>{re.sub(r'\\s+', ' ', titles[0]).strip()[:120]}</title>")

    for f in doc.xpath("//form")[:5]:
        act = (f.get("action") or "")[:120]
        method = (f.get("method") or "get").lower()
        parts.append(f'<form method="{method}" action="{act}">')
        for inp in f.xpath(".//input | .//button")[:12]:
            tag = inp.tag
            itype = inp.get("type") or ""
            iname = (inp.get("name") or inp.get("id") or "")[:40]
            ph = (inp.get("placeholder") or "")[:50]
            txt = re.sub(r"\s+", " ", (inp.text_content() or "")).strip()[:40]
            parts.append(f'<{tag} type="{itype}" name="{iname}" placeholder="{ph}">{txt}</{tag}>')
        parts.append("</form>")

    for fr in doc.xpath("//iframe")[:4]:
        parts.append(f'<iframe src="{(fr.get("src") or "")[:120]}"></iframe>')

    for sc in doc.xpath("//script[@src]")[:6]:
        parts.append(f'<script src="{(sc.get("src") or "")[:100]}"></script>')

    # Add visible headings / login prompts for semantic context
    body_txt = re.sub(r"\s+", " ", " ".join(doc.xpath("//body//text()[not(parent::script or parent::style)]"))).strip()
    if body_txt:
        parts.append(f"<text>{body_txt[:1000]}</text>")

    return "\n".join(parts)[:max_chars]
