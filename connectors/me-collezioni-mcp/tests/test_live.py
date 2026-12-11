from __future__ import annotations

import os

import pytest

from me_collezioni_mcp.clients.collezioni_public import CollezioniPublicClient
from me_collezioni_mcp.config import Settings
from me_collezioni_mcp.rate_limiter import RateLimiter

LIVE = os.getenv("LIVE_TESTS") == "1"


def _client() -> CollezioniPublicClient:
    s = Settings(min_interval_seconds=3.0, max_interval_jitter_seconds=1.0,
                 max_requests_per_minute=4, max_requests_per_hour=10)
    return CollezioniPublicClient(
        settings=s,
        rate_limiter=RateLimiter(
            min_interval_seconds=3.0,
            max_interval_jitter_seconds=1.0,
            max_requests_per_minute=4,
            max_requests_per_hour=10,
        ),
    )


@pytest.mark.live
@pytest.mark.asyncio
@pytest.mark.skipif(not LIVE, reason="Set LIVE_TESTS=1")
async def test_live_search_and_get():
    client = _client()
    try:
        res = await client.search_objects(inventory_number="Cat.2031", limit=1)
        assert res.total >= 1
        assert res.results[0].material_id == "Cat_2031"
        detail = await client.get_object(material_id="Cat_2031")
        assert detail.material_id == "Cat_2031"
        assert detail.period
    finally:
        await client.close()
