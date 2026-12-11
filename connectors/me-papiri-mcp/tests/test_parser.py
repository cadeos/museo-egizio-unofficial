from __future__ import annotations

from pathlib import Path

import pytest

from me_papiri_mcp.parser import (
    extract_lista_risultati,
    parse_document_page,
    parse_search_hit,
    strip_html,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str) -> str:
    """Load a saved catalogue page; skip the test if it is not present locally."""
    path = FIXTURES / name
    if not path.exists():
        pytest.skip(f"fixture {name} not present (see tests/fixtures/README.md)")
    return path.read_text(encoding="utf-8")


def test_strip_html():
    assert strip_html("<p><strong>Test</strong> value</p>") == "Test value"


def test_extract_lista_risultati_from_fixture():
    html = _load("search_book_of_the_dead.html")
    results = extract_lista_risultati(html)
    assert len(results) >= 1
    assert results[0]["InventoryNumber"]


def test_parse_search_hit_from_fixture():
    html = _load("search_book_of_the_dead.html")
    raw = extract_lista_risultati(html)[0]
    hit = parse_search_hit(raw, "https://collezionepapiri.museoegizio.it")
    assert hit.inventory_number
    assert hit.document_id is not None
    assert hit.page_url


def test_parse_document_page_from_fixture():
    html = _load("document_431.html")
    detail = parse_document_page(
        html,
        "https://collezionepapiri.museoegizio.it",
        "https://collezionepapiri.museoegizio.it/it-IT/document/431/",
    )
    assert detail.document_id == 431
    assert detail.epoch
    assert detail.description
