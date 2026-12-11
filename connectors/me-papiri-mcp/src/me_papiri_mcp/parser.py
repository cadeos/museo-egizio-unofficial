from __future__ import annotations

import json
import re
from html import unescape
from typing import Any
from urllib.parse import urljoin

from .models import FilterOption, PapyrusDetail, PapyrusSummary, SitemapEntry

_LISTA_RISULTATI_RE = re.compile(
    r'"listaRisultati"\s*:\s*(\[.*?\])\s*,\s*[\'"]showResults[\'"]',
    re.DOTALL,
)
_DOCUMENT_ID_RE = re.compile(r"/document/(\d+)/?")
_SECTION_RE = re.compile(
    r"<h[34][^>]*>([^<]+)</h[34]>\s*(.*?)(?=<h[34]|</section>|$)",
    re.DOTALL | re.IGNORECASE,
)
_TAG_RE = re.compile(r"<[^>]+>")

# HTML form field name -> search_papyri / list_search_filters API name
_FORM_TO_API_FILTER: dict[str, str] = {
    "textType": "text_type",
    "epoch": "epoch",
    "keywords": "keywords",
    "dynasty": "dynasty",
    "script": "script",
    "pharaoh": "pharaoh",
}
_API_TO_FORM_FILTER = {v: k for k, v in _FORM_TO_API_FILTER.items()}
VALID_FILTER_NAMES = frozenset(_API_TO_FORM_FILTER)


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


def parse_search_hit(raw: dict[str, Any], base_url: str) -> PapyrusSummary:
    document = raw.get("_document") or {}
    document_id = document.get("Id")
    if document_id is not None:
        document_id = int(document_id)

    inventory = raw.get("InventoryNumber") or raw.get("_inventoryNumbers", [None])[0]
    image_recto = raw.get("ImageRecto") or document.get("ObjectImageRecto")
    if image_recto and image_recto.startswith("/"):
        image_recto = urljoin(base_url, image_recto)

    page_url = raw.get("Url")
    if page_url and page_url.startswith("/"):
        page_url = urljoin(base_url, page_url)

    return PapyrusSummary(
        document_id=document_id,
        uid=raw.get("Uid") or document.get("Uid"),
        inventory_number=inventory,
        label=document.get("Label") or strip_html(raw.get("Description")),
        description=strip_html(raw.get("Description") or document.get("Translation")),
        text_type=document.get("TextType"),
        script=document.get("Script"),
        epoch=document.get("DateEpoch"),
        dynasty=document.get("DateDynasty"),
        pharaoh=document.get("DatePharaoh"),
        provenance_place=document.get("ProvenancePlace"),
        date_start=document.get("DateStart"),
        date_end=document.get("DateEnd"),
        image_recto_url=image_recto,
        page_url=page_url,
    )


def parse_search_hit_detail(raw: dict[str, Any], base_url: str) -> PapyrusDetail:
    summary = parse_search_hit(raw, base_url)
    document = raw.get("_document") or {}
    keywords_raw = document.get("Keywords") or document.get("KeywordList")
    keywords: list[str] = []
    if isinstance(keywords_raw, str):
        keywords = [k.strip() for k in keywords_raw.split(",") if k.strip()]
    elif isinstance(keywords_raw, list):
        keywords = [str(k).strip() for k in keywords_raw if str(k).strip()]

    return PapyrusDetail(
        **summary.model_dump(),
        bibliographical_references=strip_html(
            document.get("BibliographicalReferences")
            or (raw.get("_documentTrans") or {}).get("BibliographicalReferences")
        ),
        translation=strip_html(document.get("Translation")),
        measurements_height_mm=document.get("MeasurementsHeight"),
        measurements_width_mm=document.get("MeasurementsWidth"),
        provenance_acquisition=document.get("ProvenanceAcquisition"),
        provenance_acquisition_date=document.get("ProvenanceAcquisitionDate"),
        keywords=keywords,
        raw_document=document or None,
    )


def parse_document_page(html: str, base_url: str, page_url: str) -> PapyrusDetail:
    sections: dict[str, str] = {}
    for label, body in _SECTION_RE.findall(html):
        key = strip_html(label) or label
        value = strip_html(body)
        if value:
            sections[key] = value

    document_id_match = _DOCUMENT_ID_RE.search(page_url)
    document_id = int(document_id_match.group(1)) if document_id_match else None

    inventory = sections.get("Numero di inventario") or sections.get("Cat.2117")
    for key, value in sections.items():
        if key.startswith("Cat.") or re.match(r"Cat\.\d+", value or ""):
            inventory = value if value.startswith("Cat.") else key
            break

    title = sections.get("Descrizione generale")
    keywords = []
    if kw := sections.get("Parole chiave"):
        keywords = [k.strip() for k in kw.split(",") if k.strip()]

    image_match = re.search(r'(/media/[^"\s]+\.(?:jpg|jpeg|png|tif|tiff))', html, re.I)
    image_url = urljoin(base_url, image_match.group(1)) if image_match else None

    extra = {
        k: v
        for k, v in sections.items()
        if k
        not in {
            "Numero di inventario",
            "Descrizione generale",
            "Epoca",
            "Dinastia",
            "Faraone",
            "Provenienza",
            "Parole chiave",
            "Immagine",
            "Geroglifici",
        }
    }

    return PapyrusDetail(
        document_id=document_id,
        inventory_number=inventory,
        label=title,
        description=title,
        epoch=sections.get("Epoca"),
        dynasty=sections.get("Dinastia"),
        pharaoh=sections.get("Faraone"),
        provenance_place=sections.get("Provenienza"),
        script=sections.get("Script"),
        text_type=sections.get("Tipologia testo"),
        bibliographical_references=sections.get("Bibliografia di riferimento"),
        image_recto_url=image_url,
        page_url=page_url,
        keywords=keywords,
        extra_fields=extra,
    )


def parse_sitemap(xml: str, base_url: str) -> list[SitemapEntry]:
    entries: list[SitemapEntry] = []
    seen: set[int] = set()
    for match in re.finditer(r"<loc>([^<]+)</loc>", xml):
        url = match.group(1).strip()
        doc_match = _DOCUMENT_ID_RE.search(url)
        if not doc_match:
            continue
        doc_id = int(doc_match.group(1))
        if doc_id in seen:
            continue
        seen.add(doc_id)
        entries.append(SitemapEntry(document_id=doc_id, url=url))
    entries.sort(key=lambda item: item.document_id)
    return entries


def normalize_filter_name(filter_name: str) -> str:
    """Accept snake_case API names and legacy camelCase form names."""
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
