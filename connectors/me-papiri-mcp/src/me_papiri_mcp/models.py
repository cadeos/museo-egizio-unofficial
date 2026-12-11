from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PapyrusSummary(BaseModel):
    document_id: int | None = None
    uid: str | None = None
    inventory_number: str | None = None
    label: str | None = None
    description: str | None = None
    text_type: str | None = None
    script: str | None = None
    epoch: str | None = None
    dynasty: str | None = None
    pharaoh: str | None = None
    provenance_place: str | None = None
    date_start: int | None = None
    date_end: int | None = None
    image_recto_url: str | None = None
    page_url: str | None = None


class PapyrusDetail(PapyrusSummary):
    bibliographical_references: str | None = None
    translation: str | None = None
    measurements_height_mm: int | None = None
    measurements_width_mm: int | None = None
    provenance_acquisition: str | None = None
    provenance_acquisition_date: str | None = None
    keywords: list[str] = Field(default_factory=list)
    extra_fields: dict[str, str] = Field(default_factory=dict)
    raw_document: dict[str, Any] | None = Field(
        default=None,
        description="Raw _document payload when available (search results).",
    )


class SearchResult(BaseModel):
    query: dict[str, str]
    total: int
    results: list[PapyrusSummary]
    source: str = "tpop_public"
    cached: bool = False


class SitemapEntry(BaseModel):
    document_id: int
    url: str


class SitemapResult(BaseModel):
    total: int
    entries: list[SitemapEntry]
    cached: bool = False


class FilterOption(BaseModel):
    value: str
    label: str


class SearchFiltersResult(BaseModel):
    """Valid values for TPOP search form fields (open-access catalogue)."""

    filters: dict[str, list[FilterOption]]
    text_fields: dict[str, str] = Field(
        default_factory=lambda: {
            "description": "Free-text general description (Italian descriptions available).",
            "inventory_number": "Inventory number, e.g. Cat.2117 or Cat.1879.",
        }
    )
    notes: list[str] = Field(
        default_factory=lambda: [
            "Database language is primarily English; combine filters carefully.",
            "Some filter combinations may return zero results on the open-access subset.",
            "Use filter slugs (value) in search_papyri, not display labels.",
        ]
    )
    source: str = "tpop_public"
    cached: bool = False
