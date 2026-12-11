from __future__ import annotations

from ..config import Settings
from ..rate_limiter import RateLimiter
from .base import CollezioniClient
from .collezioni_public import CollezioniPublicClient
from .collezioni_rest import CollezioniRestClient


def create_client(
    settings: Settings | None = None,
    rate_limiter: RateLimiter | None = None,
) -> CollezioniClient:
    settings = settings or Settings.from_env()
    backend = settings.client_backend.lower().strip()

    if backend == "collezioni_public":
        return CollezioniPublicClient(settings=settings, rate_limiter=rate_limiter)
    if backend == "collezioni_rest":
        return CollezioniRestClient()

    raise ValueError(
        f"Unknown ME_COLLEZIONI_CLIENT_BACKEND={settings.client_backend!r}. "
        "Supported: collezioni_public, collezioni_rest"
    )
