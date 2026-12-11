from __future__ import annotations

from .base import TpopClient
from ..models import PapyrusDetail, SearchFiltersResult, SearchResult, SitemapResult


class TpopRestClient(TpopClient):
    """Placeholder for a future official REST API integration.

    When the museum provides documented endpoints, implement this class and
  switch `ME_CLIENT_BACKEND=tpop_rest` without touching the MCP server layer.
    """

    def __init__(self, base_url: str, api_key: str | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    async def search_papyri(self, **kwargs: object) -> SearchResult:
        raise NotImplementedError(
            "Official TPOP REST API client not configured yet. "
            "Set ME_CLIENT_BACKEND=tpop_public for the open-access POC."
        )

    async def get_papyrus(
        self,
        *,
        document_id: int | None = None,
        inventory_number: str | None = None,
    ) -> PapyrusDetail:
        raise NotImplementedError(
            "Official TPOP REST API client not configured yet. "
            "Set ME_CLIENT_BACKEND=tpop_public for the open-access POC."
        )

    async def list_public_papyri(self) -> SitemapResult:
        raise NotImplementedError(
            "Official TPOP REST API client not configured yet. "
            "Set ME_CLIENT_BACKEND=tpop_public for the open-access POC."
        )

    async def list_search_filters(
        self, *, filter_name: str | None = None
    ) -> SearchFiltersResult:
        raise NotImplementedError(
            "Official TPOP REST API client not configured yet. "
            "Set ME_CLIENT_BACKEND=tpop_public for the open-access POC."
        )

    async def close(self) -> None:
        return None
