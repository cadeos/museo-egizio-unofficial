from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ObjectSummary(BaseModel):
    """Summary of one museum object (reperto) from the online collection."""

    material_id: str | None = None
    uid: str | None = None
    inventory_number: str | None = None
    title: str | None = None
    description: str | None = None
    inventory_type: str | None = None
    image_thumb_url: str | None = None
    page_url: str | None = None
    catalogue: str = "collezioni.museoegizio.it"


class ObjectDetail(ObjectSummary):
    material: str | None = None
    dimensions: list[str] = Field(default_factory=list)
    dating: str | None = None
    period: str | None = None
    dynasty: str | None = None
    provenance: str | None = None
    acquisition: str | None = None
    cgt_number: str | None = None
    location: str | None = None
    bibliography: str | None = None
    image_urls: list[str] = Field(default_factory=list)
    extra_fields: dict[str, str] = Field(default_factory=dict)


class SearchResult(BaseModel):
    catalogue: str = "collezioni.museoegizio.it"
    query: dict[str, str]
    total: int
    results: list[ObjectSummary]
    source: str = "collezioni_public"
    cached: bool = False


class SitemapEntry(BaseModel):
    material_id: str
    url: str


class SitemapResult(BaseModel):
    catalogue: str = "collezioni.museoegizio.it"
    total: int
    entries: list[SitemapEntry]
    cached: bool = False


class FilterOption(BaseModel):
    value: str
    label: str


class SearchFiltersResult(BaseModel):
    catalogue: str = "collezioni.museoegizio.it"
    filters: dict[str, list[FilterOption]]
    text_fields: dict[str, str] = Field(
        default_factory=lambda: {
            "description": "Free-text search in object descriptions.",
            "title": "Free-text search in object titles.",
            "inventory_number": "Inventory number, e.g. Cat.2031 or S_05733.",
            "cgt": "CGT catalogue number.",
            "provenance": "Provenance text filter.",
            "acquisition": "Acquisition text filter.",
        }
    )
    notes: list[str] = Field(
        default_factory=lambda: [
            "This MCP queries the MUSEUM OBJECT COLLECTION (reperti), not the papyrus database.",
            "Use material slugs (value) for dropdown filters, not display labels.",
            "Images are CC0 — see collezioni.museoegizio.it terms of use.",
        ]
    )
    source: str = "collezioni_public"
    cached: bool = False
