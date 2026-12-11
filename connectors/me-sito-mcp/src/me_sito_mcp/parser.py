from __future__ import annotations

import html
import re
from typing import Any

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def strip_html(value: str) -> str:
    text = _TAG_RE.sub(" ", value)
    text = html.unescape(text)
    return _WS_RE.sub(" ", text).strip()


def extract_acf_text(acf: Any, parts: list[str] | None = None) -> list[str]:
    if parts is None:
        parts = []
    if isinstance(acf, str) and acf.strip():
        cleaned = strip_html(acf)
        if cleaned and cleaned not in parts:
            parts.append(cleaned)
    elif isinstance(acf, dict):
        for key in sorted(acf.keys()):
            if key.startswith("_"):
                continue
            extract_acf_text(acf[key], parts)
    elif isinstance(acf, list):
        for item in acf:
            extract_acf_text(item, parts)
    return parts


def extract_page_text(payload: dict[str, Any], max_chars: int) -> tuple[str, list[str]]:
    sections: list[str] = []

    title = payload.get("title", {})
    if isinstance(title, dict):
        title_text = strip_html(title.get("rendered", ""))
        if title_text:
            sections.append(title_text)

    for field in ("excerpt", "content"):
        block = payload.get(field, {})
        if isinstance(block, dict):
            rendered = strip_html(block.get("rendered", ""))
            if rendered:
                sections.append(rendered)

    acf_parts = extract_acf_text(payload.get("acf"))
    for part in acf_parts:
        if part not in sections:
            sections.append(part)

    full = "\n\n".join(sections)
    if len(full) > max_chars:
        full = full[: max_chars - 3].rstrip() + "..."
    return full, sections[:12]
