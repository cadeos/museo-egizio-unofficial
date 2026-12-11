from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


CONTENT_TYPES: dict[str, str] = {
    "chi_siamo_pages": "Chi siamo — storia e missione del museo",
    "discover_pages": "Collezione e ricerca — schede tematiche",
    "info_pages": "Informazioni istituzionali",
    "research_projects": "Progetti di ricerca",
    "archaeol_missions": "Missioni archeologiche",
    "news": "Notizie",
    "appointments": "Appuntamenti ed eventi",
    "exhibitions": "Mostre",
    "tours": "Tour e visite guidate",
    "faq": "Domande frequenti",
    "fondazione_pages": "Fondazione",
    "support_pages": "Sostegno al museo",
    "touring_ex_post": "Mostre itineranti",
    "page": "Pagine generiche",
    "post": "Articoli",
}


class ContentHit(BaseModel):
    id: int
    title: str
    url: str
    content_type: str
    api_url: str | None = None


class ContentDetail(BaseModel):
    id: int
    title: str
    url: str
    content_type: str
    text: str
    sections: list[str] = Field(default_factory=list)
    catalogue: str = "museoegizio.it"


class SearchResult(BaseModel):
    catalogue: str = "museoegizio.it"
    query: str
    content_type_filter: str | None = None
    total: int
    results: list[ContentHit]


class ErrorResponse(BaseModel):
    error: str
    message: str
    catalogue: str = "museoegizio.it"
    retry_after_seconds: float | None = None
    details: dict[str, Any] | None = None
