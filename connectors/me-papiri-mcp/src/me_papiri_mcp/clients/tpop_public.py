from __future__ import annotations

import hashlib
import time
from typing import Any
from urllib.parse import urlencode

import httpx

from ..config import Settings
from ..models import PapyrusDetail, SearchFiltersResult, SearchResult, SitemapResult
from ..parser import (
    extract_lista_risultati,
    normalize_filter_name,
    parse_document_page,
    parse_search_filters,
    parse_search_hit,
    parse_search_hit_detail,
    parse_sitemap,
)
from ..rate_limiter import RateLimiter
from .base import TpopClient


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


class TpopPublicClient(TpopClient):
    """Open-access client for collezionepapiri.museoegizio.it (no registration)."""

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

    async def search_papyri(
        self,
        *,
        description: str | None = None,
        inventory_number: str | None = None,
        text_type: str | None = None,
        epoch: str | None = None,
        keywords: str | None = None,
        dynasty: str | None = None,
        script: str | None = None,
        pharaoh: str | None = None,
        limit: int | None = 20,
    ) -> SearchResult:
        if not any(
            [description, inventory_number, text_type, epoch, keywords, dynasty, script, pharaoh]
        ):
            raise ValueError("Provide at least one search filter.")

        if limit is not None and (limit < 1 or limit > 50):
            raise ValueError("limit must be between 1 and 50.")

        params = {"action": "s"}
        field_map = {
            "description": description,
            "inventoryNumber": inventory_number,
            "textType": text_type,
            "epoch": epoch,
            "keywords": keywords,
            "dynasty": dynasty,
            "script": script,
            "pharaoh": pharaoh,
        }
        for key, value in field_map.items():
            if value:
                params[key] = value

        cache_key = self._search_cache_key(params)
        cached = self._search_cache.get(cache_key)
        if cached is not None:
            result: SearchResult = cached.model_copy(update={"cached": True})
            if limit is not None:
                result = result.model_copy(
                    update={"results": result.results[:limit], "cached": True}
                )
            return result

        url = f"{self._locale_path('/search/')}?{urlencode(params)}"
        html = await self._get_text(url)
        raw_results = extract_lista_risultati(html)
        summaries = [parse_search_hit(item, self.base_url) for item in raw_results]
        if limit is not None:
            summaries = summaries[:limit]

        result = SearchResult(
            query={k: v for k, v in params.items() if k != "action"},
            total=len(raw_results),
            results=summaries,
            source="tpop_public",
            cached=False,
        )
        full_result = result.model_copy(update={"results": [parse_search_hit(r, self.base_url) for r in raw_results]})
        self._search_cache.set(cache_key, full_result)
        return result

    async def get_papyrus(
        self,
        *,
        document_id: int | None = None,
        inventory_number: str | None = None,
    ) -> PapyrusDetail:
        if document_id is None and not inventory_number:
            raise ValueError("Provide document_id or inventory_number.")

        if inventory_number:
            return await self._detail_from_search(inventory_number)

        assert document_id is not None
        return await self._get_document_page(document_id)

    async def _detail_from_search(self, inventory_number: str) -> PapyrusDetail:
        params = {"action": "s", "inventoryNumber": inventory_number}
        url = f"{self._locale_path('/search/')}?{urlencode(params)}"
        html = await self._get_text(url)
        raw_results = extract_lista_risultati(html)
        if not raw_results:
            raise LookupError(f"No papyrus found for inventory number {inventory_number!r}.")
        return parse_search_hit_detail(raw_results[0], self.base_url)

    async def _get_document_page(self, document_id: int) -> PapyrusDetail:
        page_url = self._locale_path(f"/document/{document_id}/")
        html = await self._get_text(page_url)
        return parse_document_page(html, self.base_url, page_url)

    async def list_public_papyri(self) -> SitemapResult:
        cached = self._sitemap_cache.get("sitemap")
        if cached is not None:
            return cached.model_copy(update={"cached": True})

        url = f"{self.base_url}/sitemap.xml"
        xml = await self._get_text(url)
        entries = parse_sitemap(xml, self.base_url)
        result = SitemapResult(total=len(entries), entries=entries, cached=False)
        self._sitemap_cache.set("sitemap", result)
        return result

    async def list_search_filters(
        self, *, filter_name: str | None = None
    ) -> SearchFiltersResult:
        cached = self._filters_cache.get("filters")
        from_cache = cached is not None
        if not from_cache:
            html = await self._get_text(self._locale_path("/search/"))
            cached = SearchFiltersResult(
                filters=parse_search_filters(html),
                source="tpop_public",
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
            source=cached.source,
            cached=from_cache,
        )

    async def close(self) -> None:
        await self._client.aclose()
