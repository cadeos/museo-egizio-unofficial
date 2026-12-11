from __future__ import annotations

from abc import ABC, abstractmethod

from ..models import ObjectDetail, SearchFiltersResult, SearchResult, SitemapResult


class CollezioniClient(ABC):
    """Abstract access layer for collezioni.museoegizio.it (museum objects)."""

    @abstractmethod
    async def search_objects(
        self,
        *,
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
        limit: int | None = None,
    ) -> SearchResult:
        raise NotImplementedError

    @abstractmethod
    async def get_object(
        self,
        *,
        material_id: str | None = None,
        inventory_number: str | None = None,
    ) -> ObjectDetail:
        raise NotImplementedError

    @abstractmethod
    async def list_objects(self) -> SitemapResult:
        raise NotImplementedError

    @abstractmethod
    async def list_search_filters(
        self, *, filter_name: str | None = None
    ) -> SearchFiltersResult:
        raise NotImplementedError

    @abstractmethod
    async def close(self) -> None:
        raise NotImplementedError

    async def __aenter__(self) -> CollezioniClient:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()
