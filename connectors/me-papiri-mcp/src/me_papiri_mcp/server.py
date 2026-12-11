from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import AsyncIterator

from mcp.server.fastmcp import FastMCP

from .clients.factory import create_client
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
async def _client() -> AsyncIterator:
    client = create_client(_settings, _rate_limiter)
    try:
        yield client
    finally:
        await client.close()


mcp = FastMCP(
    "me-papiri-mcp",
    instructions=(
        "Museo Egizio PAPYRUS COLLECTION (TPOP) at collezionepapiri.museoegizio.it. "
        "Manuscripts, papyri, ostraca — NOT museum objects/reperti "
        "(use me-collezioni-mcp for the object catalogue). "
        "Open-access only (~130 papyri, no registration). "
        "Rate limits are strict — prefer list_search_filters and narrow queries."
    ),
)


def _json(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2, default=str)


@mcp.tool()
async def search_papyri(
    description: str | None = None,
    inventory_number: str | None = None,
    text_type: str | None = None,
    epoch: str | None = None,
    keywords: str | None = None,
    dynasty: str | None = None,
    script: str | None = None,
    pharaoh: str | None = None,
    limit: int = 10,
) -> str:
    """Search the open-access TPOP catalogue (no registration required).

    Provide at least one filter. Use list_search_filters to discover valid values.
    Database language is primarily English; general descriptions may be available in Italian.
    """
    try:
        async with _client() as client:
            result = await client.search_papyri(
                description=description,
                inventory_number=inventory_number,
                text_type=text_type,
                epoch=epoch,
                keywords=keywords,
                dynasty=dynasty,
                script=script,
                pharaoh=pharaoh,
                limit=limit,
            )
            return _json(result.model_dump())
    except RateLimitExceeded as exc:
        return _json(
            {
                "error": "rate_limit_exceeded",
                "message": str(exc),
                "retry_after_seconds": exc.retry_after_seconds,
                "rate_limiter": _rate_limiter.stats,
            }
        )
    except ValueError as exc:
        return _json({"error": "invalid_request", "message": str(exc)})


@mcp.tool()
async def get_papyrus(
    document_id: int | None = None,
    inventory_number: str | None = None,
) -> str:
    """Fetch detailed metadata for one public papyrus by document ID or inventory number.

    Examples: document_id=431, inventory_number='Cat.2117'.
    """
    try:
        async with _client() as client:
            detail = await client.get_papyrus(
                document_id=document_id,
                inventory_number=inventory_number,
            )
            return _json(detail.model_dump())
    except RateLimitExceeded as exc:
        return _json(
            {
                "error": "rate_limit_exceeded",
                "message": str(exc),
                "retry_after_seconds": exc.retry_after_seconds,
                "rate_limiter": _rate_limiter.stats,
            }
        )
    except LookupError as exc:
        return _json({"error": "not_found", "message": str(exc)})
    except ValueError as exc:
        return _json({"error": "invalid_request", "message": str(exc)})


@mcp.tool()
async def list_public_papyri() -> str:
    """List public papyrus document IDs from the site sitemap (cached up to 1 hour)."""
    try:
        async with _client() as client:
            result = await client.list_public_papyri()
            return _json(result.model_dump())
    except RateLimitExceeded as exc:
        return _json(
            {
                "error": "rate_limit_exceeded",
                "message": str(exc),
                "retry_after_seconds": exc.retry_after_seconds,
                "rate_limiter": _rate_limiter.stats,
            }
        )


@mcp.tool()
async def list_search_filters(filter_name: str | None = None) -> str:
    """List valid TPOP search filter values from the public search form.

    Optional filter_name: text_type, epoch, keywords, dynasty, script, pharaoh.
    Omit to return all dropdown filters plus free-text field hints.
    Cached up to 24 hours — safe to call before search_papyri.
    """
    try:
        async with _client() as client:
            result = await client.list_search_filters(filter_name=filter_name)
            return _json(result.model_dump())
    except RateLimitExceeded as exc:
        return _json(
            {
                "error": "rate_limit_exceeded",
                "message": str(exc),
                "retry_after_seconds": exc.retry_after_seconds,
                "rate_limiter": _rate_limiter.stats,
            }
        )
    except ValueError as exc:
        return _json({"error": "invalid_request", "message": str(exc)})


@mcp.tool()
async def rate_limit_status() -> str:
    """Return current rate-limiter usage for this MCP server process."""
    return _json({"rate_limiter": _rate_limiter.stats, "backend": _settings.client_backend})


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
