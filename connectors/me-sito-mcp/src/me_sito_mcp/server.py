from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import AsyncIterator

from mcp.server.fastmcp import FastMCP

from .client import SitoClient
from .config import Settings
from .rate_limiter import RateLimitExceeded, RateLimiter

_settings = Settings.from_env()
_rate_limiter = RateLimiter(
    min_interval_seconds=_settings.min_interval_seconds,
    max_interval_jitter_seconds=_settings.max_interval_jitter_seconds,
    max_requests_per_minute=_settings.max_requests_per_minute,
    max_requests_per_hour=_settings.max_requests_per_hour,
)


@asynccontextmanager
async def _client() -> AsyncIterator[SitoClient]:
    client = SitoClient(_settings, _rate_limiter)
    try:
        yield client
    finally:
        await client.close()


mcp = FastMCP(
    "me-sito-mcp",
    instructions=(
        "Museo Egizio INSTITUTIONAL WEBSITE — historical, narrative and editorial content "
        "from museoegizio.it (WordPress API). Use for museum history, missions, research, "
        "news and thematic pages. NOT for catalogue records — use papiri/collezioni MCPs."
    ),
)


def _json(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2, default=str)


@mcp.tool()
async def sito_search_content(
    query: str,
    content_type: str | None = None,
    limit: int = 8,
) -> str:
    """Search narrative and institutional content on museoegizio.it.

    Covers museum history, research, news, thematic pages. Use sito_list_content_types
    for valid content_type values (or omit for all types).
    """
    try:
        async with _client() as client:
            result = await client.search_content(query=query, content_type=content_type, limit=limit)
            return _json(result.model_dump())
    except RateLimitExceeded as exc:
        return _json(
            {
                "error": "rate_limit_exceeded",
                "message": str(exc),
                "catalogue": "museoegizio.it",
                "retry_after_seconds": exc.retry_after_seconds,
            }
        )
    except ValueError as exc:
        return _json({"error": "invalid_request", "message": str(exc), "catalogue": "museoegizio.it"})
    except Exception as exc:
        return _json({"error": "request_failed", "message": str(exc), "catalogue": "museoegizio.it"})


@mcp.tool()
async def sito_get_content(url: str) -> str:
    """Fetch full text of a museoegizio.it page by URL (from sito_search_content results).

    Accepts api.museoegizio.it page URLs or REST self-links.
    """
    try:
        async with _client() as client:
            result = await client.get_content(url)
            return _json(result.model_dump())
    except RateLimitExceeded as exc:
        return _json(
            {
                "error": "rate_limit_exceeded",
                "message": str(exc),
                "catalogue": "museoegizio.it",
                "retry_after_seconds": exc.retry_after_seconds,
            }
        )
    except LookupError as exc:
        return _json({"error": "not_found", "message": str(exc), "catalogue": "museoegizio.it"})
    except ValueError as exc:
        return _json({"error": "invalid_request", "message": str(exc), "catalogue": "museoegizio.it"})
    except Exception as exc:
        return _json({"error": "request_failed", "message": str(exc), "catalogue": "museoegizio.it"})


@mcp.tool()
async def sito_list_content_types() -> str:
    """List searchable content sections on museoegizio.it with Italian descriptions."""
    async with _client() as client:
        return _json(
            {
                "catalogue": "museoegizio.it",
                "public_site": _settings.public_site_url,
                "content_types": client.list_content_types(),
            }
        )


@mcp.tool()
async def sito_rate_limit_status() -> str:
    """Show current rate-limit usage for this MCP session."""
    return _json(
        {
            "catalogue": "museoegizio.it",
            "rate_limit": _rate_limiter.stats,
        }
    )


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
