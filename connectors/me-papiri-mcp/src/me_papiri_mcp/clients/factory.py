from __future__ import annotations

from ..config import Settings
from ..rate_limiter import RateLimiter
from .base import TpopClient
from .tpop_public import TpopPublicClient
from .tpop_rest import TpopRestClient


def create_client(
    settings: Settings | None = None,
    rate_limiter: RateLimiter | None = None,
) -> TpopClient:
    settings = settings or Settings.from_env()
    backend = settings.client_backend.lower().strip()

    if backend == "tpop_public":
        return TpopPublicClient(settings=settings, rate_limiter=rate_limiter)
    if backend == "tpop_rest":
        return TpopRestClient(base_url=settings.base_url)

    raise ValueError(
        f"Unknown ME_CLIENT_BACKEND={settings.client_backend!r}. "
        "Supported values: tpop_public, tpop_rest"
    )
