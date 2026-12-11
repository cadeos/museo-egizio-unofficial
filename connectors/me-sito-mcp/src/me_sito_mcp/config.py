from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    api_base_url: str = "https://api.museoegizio.it"
    public_site_url: str = "https://www.museoegizio.it"
    locale: str = "it"
    user_agent: str = "MeSitoMCP/0.1 (research POC; respectful access)"
    min_interval_seconds: float = 2.5
    max_interval_jitter_seconds: float = 1.5
    max_requests_per_minute: int = 8
    max_requests_per_hour: int = 60
    search_cache_ttl_seconds: int = 3600
    page_cache_ttl_seconds: int = 7200
    max_content_chars: int = 12000

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            api_base_url=os.getenv("ME_SITO_API_BASE_URL", cls.api_base_url).rstrip("/"),
            public_site_url=os.getenv("ME_SITO_PUBLIC_URL", cls.public_site_url).rstrip("/"),
            locale=os.getenv("ME_SITO_LOCALE", cls.locale),
            user_agent=os.getenv("ME_SITO_USER_AGENT", cls.user_agent),
            min_interval_seconds=float(os.getenv("ME_SITO_MIN_INTERVAL_SECONDS", "2.5")),
            max_interval_jitter_seconds=float(os.getenv("ME_SITO_MAX_INTERVAL_JITTER", "1.5")),
            max_requests_per_minute=int(os.getenv("ME_SITO_MAX_REQUESTS_PER_MINUTE", "8")),
            max_requests_per_hour=int(os.getenv("ME_SITO_MAX_REQUESTS_PER_HOUR", "60")),
            search_cache_ttl_seconds=int(os.getenv("ME_SITO_SEARCH_CACHE_TTL", "3600")),
            page_cache_ttl_seconds=int(os.getenv("ME_SITO_PAGE_CACHE_TTL", "7200")),
            max_content_chars=int(os.getenv("ME_SITO_MAX_CONTENT_CHARS", "12000")),
        )
