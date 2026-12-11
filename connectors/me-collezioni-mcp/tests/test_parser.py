from __future__ import annotations

from pathlib import Path

import pytest

from me_collezioni_mcp.parser import (
    extract_lista_risultati,
    parse_object_page,
    parse_search_filters,
    parse_search_hit,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str) -> str:
    """Load a saved catalogue page; skip the test if it is not present locally."""
    path = FIXTURES / name
    if not path.exists():
        pytest.skip(f"fixture {name} not present (see tests/fixtures/README.md)")
    return path.read_text(encoding="utf-8")


def test_parse_search_hit():
    html = _load("search_cat2031.html")
    raw = extract_lista_risultati(html)[0]
    hit = parse_search_hit(raw, "https://collezioni.museoegizio.it")
    assert hit.material_id == "Cat_2031"
    assert hit.inventory_number == "Cat.2031"
    assert hit.image_thumb_url


def test_parse_object_page():
    html = _load("object_cat2031.html")
    detail = parse_object_page(
        html,
        "https://collezioni.museoegizio.it",
        "https://collezioni.museoegizio.it/it-IT/material/Cat_2031/",
    )
    assert detail.material_id == "Cat_2031"
    assert detail.material
    assert detail.dynasty == "XX dinastia"
    assert detail.dimensions
    assert detail.image_urls


def test_parse_search_filters():
    html = _load("search_form.html")
    filters = parse_search_filters(html)
    assert "materials" in filters
    assert len(filters["epoch"]) >= 5
