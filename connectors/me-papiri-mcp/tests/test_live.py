from __future__ import annotations

import os

import pytest

from me_papiri_mcp.clients.tpop_public import TpopPublicClient
from me_papiri_mcp.config import Settings
from me_papiri_mcp.rate_limiter import RateLimiter

LIVE = os.getenv("LIVE_TESTS") == "1"


def _live_client() -> TpopPublicClient:
    settings = Settings(
        min_interval_seconds=3.0,
        max_interval_jitter_seconds=1.0,
        max_requests_per_minute=4,
        max_requests_per_hour=10,
    )
    return TpopPublicClient(
        settings=settings,
        rate_limiter=RateLimiter(
            min_interval_seconds=settings.min_interval_seconds,
            max_interval_jitter_seconds=settings.max_interval_jitter_seconds,
            max_requests_per_minute=settings.max_requests_per_minute,
            max_requests_per_hour=settings.max_requests_per_hour,
        ),
    )


@pytest.mark.live
@pytest.mark.asyncio
@pytest.mark.skipif(not LIVE, reason="Set LIVE_TESTS=1 to run polite live checks")
async def test_live_search_one_result():
    client = _live_client()
    try:
        result = await client.search_papyri(
            inventory_number="Cat.2117",
            limit=1,
        )
        assert result.total >= 1
        assert result.results[0].inventory_number
    finally:
        await client.close()


@pytest.mark.live
@pytest.mark.asyncio
@pytest.mark.skipif(not LIVE, reason="Set LIVE_TESTS=1 to run polite live checks")
async def test_live_get_papyrus_by_document_id():
    client = _live_client()
    try:
        detail = await client.get_papyrus(document_id=431)
        assert detail.document_id == 431
        assert detail.description or detail.label
    finally:
        await client.close()
