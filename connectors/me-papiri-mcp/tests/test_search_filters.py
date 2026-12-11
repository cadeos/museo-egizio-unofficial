from __future__ import annotations

from pathlib import Path

import pytest

from me_papiri_mcp.parser import (
    normalize_filter_name,
    parse_search_filters,
    VALID_FILTER_NAMES,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str) -> str:
    """Load a saved catalogue page; skip the test if it is not present locally."""
    path = FIXTURES / name
    if not path.exists():
        pytest.skip(f"fixture {name} not present (see tests/fixtures/README.md)")
    return path.read_text(encoding="utf-8")


def test_parse_search_filters_from_fixture():
    html = _load("search_form.html")
    filters = parse_search_filters(html)
    assert set(filters.keys()) == set(VALID_FILTER_NAMES)
    assert len(filters["text_type"]) >= 50
    assert len(filters["keywords"]) >= 100
    assert any(o.value == "topographical-text" for o in filters["text_type"])
    assert any(o.value == "hieratic" for o in filters["script"])


def test_normalize_filter_name_accepts_aliases():
    assert normalize_filter_name("textType") == "text_type"
    assert normalize_filter_name("text_type") == "text_type"


def test_normalize_filter_name_rejects_unknown():
    with pytest.raises(ValueError, match="Unknown filter"):
        normalize_filter_name("not-a-filter")
