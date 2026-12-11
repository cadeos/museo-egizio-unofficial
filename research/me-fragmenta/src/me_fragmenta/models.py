from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class SourceKind(str, Enum):
    APIS_MICHIGAN = "apis_michigan"
    TPOP_OPEN = "tpop_open"


class ImageSide(str, Enum):
    RECTO = "recto"
    VERSO = "verso"
    UNKNOWN = "unknown"


class CatalogImage(BaseModel):
    side: ImageSide = ImageSide.UNKNOWN
    url: str
    local_path: str | None = None
    width: int | None = None
    height: int | None = None
    downloaded: bool = False


class CatalogEntry(BaseModel):
    """One harvestable papyrus image (document + side)."""

    catalog_id: str
    source: SourceKind
    title: str | None = None
    inventory_number: str | None = None
    page_url: str | None = None
    license: str = "public-domain"
    image: CatalogImage
    metadata: dict[str, Any] = Field(default_factory=dict)


class FragmentRecord(BaseModel):
    id: int
    file: str
    centroid: tuple[float, float]
    bbox: tuple[int, int, int, int]
    polygon: list[tuple[float, float]]


class JoinRecord(BaseModel):
    a: int
    b: int
    offset_a_to_b: tuple[float, float]
    angle_deg: float = 0.0


class SyntheticSample(BaseModel):
    synthetic_id: str
    source_catalog_id: str
    source: SourceKind
    difficulty: Literal["L1", "L2", "L3"]
    source_image: str
    fracture_schema: str | None = None
    fragments: list[FragmentRecord]
    joins: list[JoinRecord]
    params: dict[str, Any] = Field(default_factory=dict)
