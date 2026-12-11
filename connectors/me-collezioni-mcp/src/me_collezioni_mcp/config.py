from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Runtime configuration for the Collezioni (objects) catalogue."""

    base_url: str = "https://collezioni.museoegizio.it"
    locale: str = "it-IT"
    client_backend: str = "collezioni_public"  # future: "collezioni_rest"
    catalogue_name: str = "Museo Egizio — Collezione online (reperti)"

    min_interval_seconds: float = 2.5
    max_interval_jitter_seconds: float = 1.5
    max_requests_per_minute: int = 8
    max_requests_per_hour: int = 60

    http_timeout_seconds: float = 30.0
    user_agent: str = (
        "MuseoEgizio-Collezioni-MCP-POC/0.1 (+research POC; polite access)"
    )

    search_cache_ttl_seconds: int = 300
    sitemap_cache_ttl_seconds: int = 3600
    filters_cache_ttl_seconds: int = 86400

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            base_url=os.getenv("ME_COLLEZIONI_BASE_URL", cls.base_url),
            locale=os.getenv("ME_COLLEZIONI_LOCALE", cls.locale),
            client_backend=os.getenv(
                "ME_COLLEZIONI_CLIENT_BACKEND", cls.client_backend
            ),
            min_interval_seconds=float(
                os.getenv("ME_COLLEZIONI_MIN_INTERVAL_SECONDS", cls.min_interval_seconds)
            ),
            max_interval_jitter_seconds=float(
                os.getenv(
                    "ME_COLLEZIONI_MAX_INTERVAL_JITTER_SECONDS",
                    cls.max_interval_jitter_seconds,
                )
            ),
            max_requests_per_minute=int(
                os.getenv(
                    "ME_COLLEZIONI_MAX_REQUESTS_PER_MINUTE",
                    cls.max_requests_per_minute,
                )
            ),
            max_requests_per_hour=int(
                os.getenv(
                    "ME_COLLEZIONI_MAX_REQUESTS_PER_HOUR", cls.max_requests_per_hour
                )
            ),
            http_timeout_seconds=float(
                os.getenv(
                    "ME_COLLEZIONI_HTTP_TIMEOUT_SECONDS", cls.http_timeout_seconds
                )
            ),
            user_agent=os.getenv("ME_COLLEZIONI_USER_AGENT", cls.user_agent),
            search_cache_ttl_seconds=int(
                os.getenv(
                    "ME_COLLEZIONI_SEARCH_CACHE_TTL_SECONDS",
                    cls.search_cache_ttl_seconds,
                )
            ),
            sitemap_cache_ttl_seconds=int(
                os.getenv(
                    "ME_COLLEZIONI_SITEMAP_CACHE_TTL_SECONDS",
                    cls.sitemap_cache_ttl_seconds,
                )
            ),
            filters_cache_ttl_seconds=int(
                os.getenv(
                    "ME_COLLEZIONI_FILTERS_CACHE_TTL_SECONDS",
                    cls.filters_cache_ttl_seconds,
                )
            ),
        )
