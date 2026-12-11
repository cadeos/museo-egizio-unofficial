from __future__ import annotations

from .base import CollezioniClient
from ..models import ObjectDetail, SearchFiltersResult, SearchResult, SitemapResult


class CollezioniRestClient(CollezioniClient):
    """Placeholder for a future official REST API."""

    async def search_objects(self, **kwargs: object) -> SearchResult:
        raise NotImplementedError(
            "Official Collezioni REST API not configured. "
            "Set ME_COLLEZIONI_CLIENT_BACKEND=collezioni_public."
        )

    async def get_object(
        self,
        *,
        material_id: str | None = None,
        inventory_number: str | None = None,
    ) -> ObjectDetail:
        raise NotImplementedError(
            "Official Collezioni REST API not configured. "
            "Set ME_COLLEZIONI_CLIENT_BACKEND=collezioni_public."
        )

    async def list_objects(self) -> SitemapResult:
        raise NotImplementedError(
            "Official Collezioni REST API not configured. "
            "Set ME_COLLEZIONI_CLIENT_BACKEND=collezioni_public."
        )

    async def list_search_filters(
        self, *, filter_name: str | None = None
    ) -> SearchFiltersResult:
        raise NotImplementedError(
            "Official Collezioni REST API not configured. "
            "Set ME_COLLEZIONI_CLIENT_BACKEND=collezioni_public."
        )

    async def close(self) -> None:
        return None
