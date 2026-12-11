from __future__ import annotations

from abc import ABC, abstractmethod

from ..models import PapyrusDetail, SearchFiltersResult, SearchResult, SitemapResult


class TpopClient(ABC):
    """Abstract access layer for TPOP / Museo Egizio papyrus data."""

    @abstractmethod
    async def search_papyri(
        self,
        *,
        description: str | None = None,
        inventory_number: str | None = None,
        text_type: str | None = None,
        epoch: str | None = None,
        keywords: str | None = None,
        dynasty: str | None = None,
        script: str | None = None,
        pharaoh: str | None = None,
        limit: int | None = None,
    ) -> SearchResult:
        raise NotImplementedError

    @abstractmethod
    async def get_papyrus(
        self,
        *,
        document_id: int | None = None,
        inventory_number: str | None = None,
    ) -> PapyrusDetail:
        raise NotImplementedError

    @abstractmethod
    async def list_public_papyri(self) -> SitemapResult:
        raise NotImplementedError

    @abstractmethod
    async def list_search_filters(
        self, *, filter_name: str | None = None
    ) -> SearchFiltersResult:
        raise NotImplementedError

    @abstractmethod
    async def close(self) -> None:
        raise NotImplementedError

    async def __aenter__(self) -> TpopClient:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()
