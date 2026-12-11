from __future__ import annotations

import json
import re
from html import unescape
from typing import Any
from urllib.parse import urljoin

from .models import FilterOption, ObjectDetail, ObjectSummary, SitemapEntry

_LISTA_RISULTATI_RE = re.compile(
    r'"listaRisultati"\s*:\s*(\[.*?\])\s*,\s*"showResults"',
    re.DOTALL,
)
_MATERIAL_ID_RE = re.compile(r"/material/([^/?#]+)")
_ROW_RE = re.compile(
    r'<div class="row no-gutters[^"]*">\s*'
    r'<div class="col-lg-3">\s*<label[^>]*>([^<]+)</label>\s*</div>\s*'
    r'<div class="col-lg-9">(.*?)</div>\s*</div>',
    re.DOTALL | re.IGNORECASE,
)
_VALUE_RE = re.compile(
    r'<span class="value"[^>]*>([^<]*)</span>|<div class="value"[^>]*>([^<]*)</div>',
    re.IGNORECASE,
)
_TAG_RE = re.compile(r"<[^>]+>")

_FORM_TO_API_FILTER: dict[str, str] = {
    "materials": "materials",
    "yearFrom": "year_from",
    "yearTo": "year_to",
    "epoch": "epoch",
    "dynasty": "dynasty",
    "pharaoh": "pharaoh",
}
_API_TO_FORM_FILTER = {v: k for k, v in _FORM_TO_API_FILTER.items()}
VALID_FILTER_NAMES = frozenset(_API_TO_FORM_FILTER)

_LABEL_MAP = {
    "nr. inv.:": "inventory_number",
    "materiale:": "material",
    "dimensioni:": "dimensions",
    "datazione:": "dating",
    "periodo:": "period",
    "dinastia:": "dynasty",
    "provenienza:": "provenance",
    "acquisizione:": "acquisition",
    "cgt:": "cgt_number",
    "collocazione:": "location",
    "bibliografia scelta:": "bibliography",
}


def strip_html(value: str | None) -> str | None:
    if not value:
        return None
    text = unescape(_TAG_RE.sub(" ", value))
    text = re.sub(r"\s+", " ", text).strip()
    return text or None


def extract_lista_risultati(html: str) -> list[dict[str, Any]]:
    match = _LISTA_RISULTATI_RE.search(html)
    if not match:
        return []
    return json.loads(match.group(1))


def material_id_from_link(link: str | None) -> str | None:
    if not link:
        return None
    match = _MATERIAL_ID_RE.search(link)
    return match.group(1) if match else None


def parse_search_hit(raw: dict[str, Any], base_url: str) -> ObjectSummary:
    link = raw.get("Link")
    thumb = raw.get("ImageThumb")
    if thumb and thumb.startswith("/"):
        thumb = urljoin(base_url, thumb)
    page_url = link
    if page_url and page_url.startswith("/"):
        page_url = urljoin(base_url, page_url)

    return ObjectSummary(
        material_id=material_id_from_link(link),
        uid=raw.get("Uid"),
        inventory_number=raw.get("Label") or raw.get("Cat"),
        title=raw.get("Title"),
        description=raw.get("Description"),
        inventory_type=raw.get("InvType"),
        image_thumb_url=thumb,
        page_url=page_url,
    )


def parse_object_page(html: str, base_url: str, page_url: str) -> ObjectDetail:
    fields: dict[str, Any] = {}
    for label, body in _ROW_RE.findall(html):
        key = _LABEL_MAP.get(label.strip().lower())
        if not key:
            continue
        values = [
            strip_html(m[0] or m[1])
            for m in _VALUE_RE.findall(body)
            if strip_html(m[0] or m[1])
        ]
        if not values:
            continue
        if key == "dimensions":
            fields[key] = values
        else:
            fields[key] = values[0]

    material_id = material_id_from_link(page_url)
    title_match = re.search(r"<title>Collezione online - ([^<]+)</title>", html)
    title = unescape(title_match.group(1).strip()) if title_match else None

    images = sorted(
        {
            urljoin(base_url, path.rstrip("');"))
            for path in re.findall(r"/public/objects/images/[A-Za-z0-9_]+(?:_small|_full)?\.jpg", html)
        }
    )

    extra = {
        k: v
        for k, v in fields.items()
        if k
        not in {
            "inventory_number",
            "material",
            "dimensions",
            "dating",
            "period",
            "dynasty",
            "provenance",
            "acquisition",
            "cgt_number",
            "location",
            "bibliography",
        }
    }

    return ObjectDetail(
        material_id=material_id,
        inventory_number=fields.get("inventory_number"),
        title=title,
        description=title,
        material=fields.get("material"),
        dimensions=fields.get("dimensions", []),
        dating=fields.get("dating"),
        period=fields.get("period"),
        dynasty=fields.get("dynasty"),
        provenance=fields.get("provenance"),
        acquisition=fields.get("acquisition"),
        cgt_number=fields.get("cgt_number"),
        location=fields.get("location"),
        bibliography=fields.get("bibliography"),
        image_urls=images,
        image_thumb_url=next((u for u in images if "_small" in u), images[0] if images else None),
        page_url=page_url,
        extra_fields=extra,
    )


def normalize_filter_name(filter_name: str) -> str:
    key = filter_name.strip()
    if key in _FORM_TO_API_FILTER:
        return _FORM_TO_API_FILTER[key]
    if key in VALID_FILTER_NAMES:
        return key
    raise ValueError(
        f"Unknown filter {filter_name!r}. "
        f"Valid values: {', '.join(sorted(VALID_FILTER_NAMES))}"
    )


def parse_search_filters(html: str) -> dict[str, list[FilterOption]]:
    filters: dict[str, list[FilterOption]] = {}
    for form_name, api_name in _FORM_TO_API_FILTER.items():
        match = re.search(
            rf'<select[^>]*name="{re.escape(form_name)}"[^>]*>(.*?)</select>',
            html,
            re.DOTALL | re.IGNORECASE,
        )
        if not match:
            continue
        options: list[FilterOption] = []
        for value, label in re.findall(
            r'<option[^>]*value="([^"]*)"[^>]*>([^<]*)</option>',
            match.group(1),
            flags=re.IGNORECASE,
        ):
            value = value.strip()
            label = unescape(label.strip())
            if not value:
                continue
            options.append(FilterOption(value=value, label=label))
        filters[api_name] = options
    return filters


def parse_sitemap(xml: str, base_url: str) -> list[SitemapEntry]:
    entries: list[SitemapEntry] = []
    seen: set[str] = set()
    for match in re.finditer(r"<loc>([^<]+)</loc>", xml):
        url = match.group(1).strip()
        material_match = _MATERIAL_ID_RE.search(url)
        if not material_match:
            continue
        material_id = material_match.group(1)
        if material_id in seen:
            continue
        seen.add(material_id)
        entries.append(SitemapEntry(material_id=material_id, url=url))
    entries.sort(key=lambda item: item.material_id)
    return entries
