from __future__ import annotations

import hashlib
import time
from typing import Any
from urllib.parse import urlencode

import httpx

from ..config import Settings
from ..models import ObjectDetail, SearchFiltersResult, SearchResult, SitemapResult
from ..parser import (
    extract_lista_risultati,
    material_id_from_link,
    normalize_filter_name,
    parse_object_page,
    parse_search_filters,
    parse_search_hit,
    parse_sitemap,
)
from ..rate_limiter import RateLimiter
from .base import CollezioniClient


class _TTLCache:
    def __init__(self, ttl_seconds: int) -> None:
        self.ttl_seconds = ttl_seconds
        self._entries: dict[str, tuple[float, Any]] = {}

    def get(self, key: str) -> Any | None:
        entry = self._entries.get(key)
        if not entry:
            return None
        expires_at, value = entry
        if time.monotonic() > expires_at:
            self._entries.pop(key, None)
            return None
        return value

    def set(self, key: str, value: Any) -> None:
        self._entries[key] = (time.monotonic() + self.ttl_seconds, value)


class CollezioniPublicClient(CollezioniClient):
    """Open-access client for collezioni.museoegizio.it."""

    def __init__(self, settings: Settings, rate_limiter: RateLimiter | None = None) -> None:
        self.settings = settings
        self.rate_limiter = rate_limiter or RateLimiter(
            min_interval_seconds=settings.min_interval_seconds,
            max_interval_jitter_seconds=settings.max_interval_jitter_seconds,
            max_requests_per_minute=settings.max_requests_per_minute,
            max_requests_per_hour=settings.max_requests_per_hour,
        )
        self._search_cache = _TTLCache(settings.search_cache_ttl_seconds)
        self._sitemap_cache = _TTLCache(settings.sitemap_cache_ttl_seconds)
        self._filters_cache = _TTLCache(settings.filters_cache_ttl_seconds)
        self._client = httpx.AsyncClient(
            timeout=settings.http_timeout_seconds,
            headers={
                "User-Agent": settings.user_agent,
                "Accept": "text/html,application/xhtml+xml",
                "Accept-Language": "it-IT,it;q=0.9,en;q=0.8",
            },
            follow_redirects=True,
        )

    @property
    def base_url(self) -> str:
        return self.settings.base_url.rstrip("/")

    def _locale_path(self, suffix: str) -> str:
        suffix = suffix if suffix.startswith("/") else f"/{suffix}"
        return f"{self.base_url}/{self.settings.locale}{suffix}"

    async def _get_text(self, url: str) -> str:
        await self.rate_limiter.acquire()
        response = await self._client.get(url)
        response.raise_for_status()
        return response.text

    def _search_cache_key(self, params: dict[str, str]) -> str:
        encoded = urlencode(sorted(params.items()))
        return hashlib.sha256(encoded.encode()).hexdigest()

    async def search_objects(
        self,
        *,
        description: str | None = None,
        title: str | None = None,
        inventory_number: str | None = None,
        cgt: str | None = None,
        year_from: str | None = None,
        year_to: str | None = None,
        materials: str | None = None,
        provenance: str | None = None,
        acquisition: str | None = None,
        epoch: str | None = None,
        dynasty: str | None = None,
        pharaoh: str | None = None,
        limit: int | None = 20,
    ) -> SearchResult:
        if not any(
            [
                description,
                title,
                inventory_number,
                cgt,
                year_from,
                year_to,
                materials,
                provenance,
                acquisition,
                epoch,
                dynasty,
                pharaoh,
            ]
        ):
            raise ValueError("Provide at least one search filter.")

        if limit is not None and (limit < 1 or limit > 50):
            raise ValueError("limit must be between 1 and 50.")

        params = {"action": "s"}
        field_map = {
            "description": description,
            "title": title,
            "inventoryNumber": inventory_number,
            "cgt": cgt,
            "yearFrom": year_from,
            "yearTo": year_to,
            "materials": materials,
            "provenance": provenance,
            "acquisition": acquisition,
            "epoch": epoch,
            "dynasty": dynasty,
            "pharaoh": pharaoh,
        }
        for key, value in field_map.items():
            if value:
                params[key] = value

        cache_key = self._search_cache_key(params)
        cached = self._search_cache.get(cache_key)
        if cached is not None:
            result: SearchResult = cached
            sliced = result.results[:limit] if limit is not None else result.results
            return result.model_copy(update={"results": sliced, "cached": True})

        url = f"{self._locale_path('/search/')}?{urlencode(params)}"
        html = await self._get_text(url)
        raw_results = extract_lista_risultati(html)
        summaries = [parse_search_hit(item, self.base_url) for item in raw_results]

        full = SearchResult(
            query={k: v for k, v in params.items() if k != "action"},
            total=len(raw_results),
            results=summaries,
            cached=False,
        )
        self._search_cache.set(cache_key, full)

        if limit is not None:
            return full.model_copy(update={"results": summaries[:limit]})
        return full

    async def get_object(
        self,
        *,
        material_id: str | None = None,
        inventory_number: str | None = None,
    ) -> ObjectDetail:
        if not material_id and not inventory_number:
            raise ValueError("Provide material_id or inventory_number.")

        if not material_id and inventory_number:
            search = await self.search_objects(inventory_number=inventory_number, limit=1)
            if not search.results:
                raise LookupError(f"No object found for inventory {inventory_number!r}.")
            material_id = search.results[0].material_id
            if not material_id:
                raise LookupError(
                    f"Object found but material_id missing for {inventory_number!r}."
                )

        page_url = self._locale_path(f"/material/{material_id}/")
        html = await self._get_text(page_url)
        return parse_object_page(html, self.base_url, page_url)

    async def list_objects(self) -> SitemapResult:
        cached = self._sitemap_cache.get("sitemap")
        from_cache = cached is not None
        if not from_cache:
            xml = await self._get_text(f"{self.base_url}/sitemap.xml")
            entries = parse_sitemap(xml, self.base_url)
            cached = SitemapResult(total=len(entries), entries=entries, cached=False)
            self._sitemap_cache.set("sitemap", cached)
        return cached.model_copy(update={"cached": from_cache})

    async def list_search_filters(
        self, *, filter_name: str | None = None
    ) -> SearchFiltersResult:
        cached = self._filters_cache.get("filters")
        from_cache = cached is not None
        if not from_cache:
            html = await self._get_text(self._locale_path("/search/"))
            cached = SearchFiltersResult(
                filters=parse_search_filters(html),
                cached=False,
            )
            self._filters_cache.set("filters", cached)

        if filter_name is None:
            return cached.model_copy(update={"cached": from_cache})

        api_name = normalize_filter_name(filter_name)
        if api_name not in cached.filters:
            raise ValueError(f"Filter {filter_name!r} not found on the search page.")
        return SearchFiltersResult(
            filters={api_name: cached.filters[api_name]},
            cached=from_cache,
        )

    async def close(self) -> None:
        await self._client.aclose()
