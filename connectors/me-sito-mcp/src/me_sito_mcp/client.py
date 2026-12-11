from __future__ import annotations

import time
from typing import Any

import httpx

from .config import Settings
from .models import CONTENT_TYPES, ContentDetail, ContentHit, SearchResult
from .parser import extract_page_text, strip_html
from .rate_limiter import RateLimiter


class _TTLCache:
    def __init__(self, ttl_seconds: int) -> None:
        self._ttl = ttl_seconds
        self._data: dict[str, tuple[float, Any]] = {}

    def get(self, key: str) -> Any | None:
        entry = self._data.get(key)
        if not entry:
            return None
        expires, value = entry
        if time.monotonic() > expires:
            del self._data[key]
            return None
        return value

    def set(self, key: str, value: Any) -> None:
        self._data[key] = (time.monotonic() + self._ttl, value)


class SitoClient:
    def __init__(self, settings: Settings, rate_limiter: RateLimiter) -> None:
        self.settings = settings
        self.rate_limiter = rate_limiter
        self._client = httpx.AsyncClient(
            headers={"User-Agent": settings.user_agent, "Accept": "application/json"},
            timeout=30.0,
            follow_redirects=True,
        )
        self._search_cache = _TTLCache(settings.search_cache_ttl_seconds)
        self._page_cache = _TTLCache(settings.page_cache_ttl_seconds)

    async def close(self) -> None:
        await self._client.aclose()

    @property
    def api_root(self) -> str:
        return f"{self.settings.api_base_url}/wp-json/wp/v2"

    async def _get_json(self, url: str) -> Any:
        await self.rate_limiter.acquire()
        response = await self._client.get(url)
        response.raise_for_status()
        return response.json()

    async def _get_json_with_params(self, url: str, params: dict[str, str | int]) -> Any:
        await self.rate_limiter.acquire()
        response = await self._client.get(url, params=params)
        response.raise_for_status()
        return response.json()

    async def search_content(
        self,
        query: str,
        content_type: str | None = None,
        limit: int = 8,
    ) -> SearchResult:
        query = query.strip()
        if not query:
            raise ValueError("query is required")

        limit = max(1, min(limit, 20))
        cache_key = f"search:{query}:{content_type}:{limit}"
        cached = self._search_cache.get(cache_key)
        if cached:
            return cached

        params: dict[str, str | int] = {"search": query, "per_page": limit}
        if content_type:
            if content_type not in CONTENT_TYPES and content_type != "any":
                raise ValueError(f"Unknown content_type. Use sito_list_content_types.")
            if content_type != "any":
                params["subtype"] = content_type

        url = f"{self.api_root}/search"
        raw = await self._get_json_with_params(url, params)

        hits: list[ContentHit] = []
        for item in raw:
            subtype = item.get("subtype") or item.get("type") or "page"
            api_url = None
            links = item.get("_links", {})
            self_link = links.get("self", [{}])[0].get("href")
            if isinstance(self_link, str):
                api_url = self_link
            hits.append(
                ContentHit(
                    id=int(item["id"]),
                    title=strip_html(str(item.get("title", ""))),
                    url=str(item.get("url", "")),
                    content_type=str(subtype),
                    api_url=api_url,
                )
            )

        result = SearchResult(
            query=query,
            content_type_filter=content_type,
            total=len(hits),
            results=hits,
        )
        self._search_cache.set(cache_key, result)
        return result

    async def get_content(self, url: str) -> ContentDetail:
        url = url.strip()
        if not url:
            raise ValueError("url is required")

        cached = self._page_cache.get(url)
        if cached:
            return cached

        api_url = url
        if "/wp-json/" not in api_url:
            hit = await self.search_content(url, limit=1)
            if not hit.results:
                raise LookupError(f"No content found for: {url}")
            api_url = hit.results[0].api_url or hit.results[0].url

        if "/wp-json/" not in api_url:
            raise LookupError(f"Cannot resolve API URL for: {url}")

        payload = await self._get_json(api_url)
        if isinstance(payload, list):
            if not payload:
                raise LookupError(f"No content found for: {url}")
            payload = payload[0]

        text, sections = extract_page_text(payload, self.settings.max_content_chars)
        title_block = payload.get("title", {})
        title = strip_html(title_block.get("rendered", "")) if isinstance(title_block, dict) else ""

        detail = ContentDetail(
            id=int(payload.get("id", 0)),
            title=title,
            url=str(payload.get("link", url)),
            content_type=str(payload.get("type", "page")),
            text=text,
            sections=sections,
        )
        self._page_cache.set(url, detail)
        return detail

    def list_content_types(self) -> dict[str, str]:
        return dict(CONTENT_TYPES)
