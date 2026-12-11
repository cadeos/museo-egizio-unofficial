from __future__ import annotations

import asyncio
import random
import time
from collections import deque
from dataclasses import dataclass, field


class RateLimitExceeded(Exception):
    """Raised when configured limits would be exceeded."""

    def __init__(self, message: str, retry_after_seconds: float | None = None):
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


@dataclass
class RateLimiter:
    """Conservative, human-like request pacing."""

    min_interval_seconds: float = 2.5
    max_interval_jitter_seconds: float = 1.5
    max_requests_per_minute: int = 8
    max_requests_per_hour: int = 60

    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)
    _last_request_at: float | None = field(default=None, init=False, repr=False)
    _minute_window: deque[float] = field(default_factory=deque, init=False, repr=False)
    _hour_window: deque[float] = field(default_factory=deque, init=False, repr=False)

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            self._prune(now)

            if len(self._hour_window) >= self.max_requests_per_hour:
                retry = 3600 - (now - self._hour_window[0])
                raise RateLimitExceeded(
                    "Hourly request budget exhausted for this MCP session.",
                    retry_after_seconds=max(retry, 60.0),
                )

            if len(self._minute_window) >= self.max_requests_per_minute:
                retry = 60 - (now - self._minute_window[0])
                raise RateLimitExceeded(
                    "Per-minute request budget exhausted. Please wait before retrying.",
                    retry_after_seconds=max(retry, 5.0),
                )

            if self._last_request_at is not None:
                elapsed = now - self._last_request_at
                jitter = random.uniform(0.0, self.max_interval_jitter_seconds)
                wait_for = self.min_interval_seconds + jitter - elapsed
                if wait_for > 0:
                    await asyncio.sleep(wait_for)
                    now = time.monotonic()
                    self._prune(now)

            self._last_request_at = now
            self._minute_window.append(now)
            self._hour_window.append(now)

    def _prune(self, now: float) -> None:
        while self._minute_window and now - self._minute_window[0] > 60:
            self._minute_window.popleft()
        while self._hour_window and now - self._hour_window[0] > 3600:
            self._hour_window.popleft()

    @property
    def stats(self) -> dict[str, int | float | None]:
        return {
            "requests_last_minute": len(self._minute_window),
            "requests_last_hour": len(self._hour_window),
            "max_requests_per_minute": self.max_requests_per_minute,
            "max_requests_per_hour": self.max_requests_per_hour,
            "min_interval_seconds": self.min_interval_seconds,
        }
