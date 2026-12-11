from __future__ import annotations

import asyncio
import time

import pytest

from me_papiri_mcp.rate_limiter import RateLimitExceeded, RateLimiter


@pytest.mark.asyncio
async def test_rate_limiter_enforces_min_interval():
    limiter = RateLimiter(
        min_interval_seconds=0.2,
        max_interval_jitter_seconds=0.0,
        max_requests_per_minute=10,
        max_requests_per_hour=100,
    )
    start = time.monotonic()
    await limiter.acquire()
    await limiter.acquire()
    elapsed = time.monotonic() - start
    assert elapsed >= 0.2


@pytest.mark.asyncio
async def test_rate_limiter_blocks_per_minute_budget():
    limiter = RateLimiter(
        min_interval_seconds=0.0,
        max_interval_jitter_seconds=0.0,
        max_requests_per_minute=2,
        max_requests_per_hour=100,
    )
    await limiter.acquire()
    await limiter.acquire()
    with pytest.raises(RateLimitExceeded):
        await limiter.acquire()
