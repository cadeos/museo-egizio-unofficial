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
    "me-collezioni-mcp",
    instructions=(
        "Museo Egizio ONLINE COLLECTION — archaeological objects (reperti) at "
        "collezioni.museoegizio.it (~4,700+ items, CC0 images). "
        "This is NOT the papyrus database (use me-papiri-mcp for papyri). "
        "Rate limits are strict — use list_search_filters before searching."
    ),
)


def _json(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2, default=str)


@mcp.tool()
async def collezioni_search_objects(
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
    limit: int = 10,
) -> str:
    """Search the Museo Egizio OBJECT collection (reperti) at collezioni.museoegizio.it.

    NOT for papyri — use the me-papiri-mcp MCP for the papyrus database.
    Provide at least one filter. Use collezioni_list_search_filters for valid values.
    """
    try:
        async with _client() as client:
            result = await client.search_objects(
                description=description,
                title=title,
                inventory_number=inventory_number,
                cgt=cgt,
                year_from=year_from,
                year_to=year_to,
                materials=materials,
                provenance=provenance,
                acquisition=acquisition,
                epoch=epoch,
                dynasty=dynasty,
                pharaoh=pharaoh,
                limit=limit,
            )
            return _json(result.model_dump())
    except RateLimitExceeded as exc:
        return _json(
            {
                "error": "rate_limit_exceeded",
                "catalogue": "collezioni.museoegizio.it",
                "message": str(exc),
                "retry_after_seconds": exc.retry_after_seconds,
                "rate_limiter": _rate_limiter.stats,
            }
        )
    except ValueError as exc:
        return _json({"error": "invalid_request", "message": str(exc)})


@mcp.tool()
async def collezioni_get_object(
    material_id: str | None = None,
    inventory_number: str | None = None,
) -> str:
    """Get one museum object (reperto) by material slug or inventory number.

    Examples: material_id='Cat_2031', inventory_number='Cat.2031'.
    Queries collezioni.museoegizio.it — NOT the papyrus catalogue.
    """
    try:
        async with _client() as client:
            detail = await client.get_object(
                material_id=material_id,
                inventory_number=inventory_number,
            )
            return _json(detail.model_dump())
    except RateLimitExceeded as exc:
        return _json(
            {
                "error": "rate_limit_exceeded",
                "catalogue": "collezioni.museoegizio.it",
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
async def collezioni_list_objects() -> str:
    """List object material IDs from the Collezioni sitemap (cached up to 1 hour)."""
    try:
        async with _client() as client:
            result = await client.list_objects()
            return _json(result.model_dump())
    except RateLimitExceeded as exc:
        return _json(
            {
                "error": "rate_limit_exceeded",
                "catalogue": "collezioni.museoegizio.it",
                "message": str(exc),
                "retry_after_seconds": exc.retry_after_seconds,
                "rate_limiter": _rate_limiter.stats,
            }
        )


@mcp.tool()
async def collezioni_list_search_filters(filter_name: str | None = None) -> str:
    """List valid search filters for the OBJECT collection (collezioni.museoegizio.it).

    filter_name: materials, year_from, year_to, epoch, dynasty, pharaoh.
    Cached 24h. NOT for the papyrus database.
    """
    try:
        async with _client() as client:
            result = await client.list_search_filters(filter_name=filter_name)
            return _json(result.model_dump())
    except RateLimitExceeded as exc:
        return _json(
            {
                "error": "rate_limit_exceeded",
                "catalogue": "collezioni.museoegizio.it",
                "message": str(exc),
                "retry_after_seconds": exc.retry_after_seconds,
                "rate_limiter": _rate_limiter.stats,
            }
        )
    except ValueError as exc:
        return _json({"error": "invalid_request", "message": str(exc)})


@mcp.tool()
async def collezioni_rate_limit_status() -> str:
    """Rate-limiter status for the Collezioni (reperti) MCP server."""
    return _json(
        {
            "catalogue": "collezioni.museoegizio.it",
            "rate_limiter": _rate_limiter.stats,
            "backend": _settings.client_backend,
        }
    )


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
