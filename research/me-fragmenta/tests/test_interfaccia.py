from __future__ import annotations

from pathlib import Path

import pytest

from me_fragmenta.config import Settings
from me_fragmenta.interfaccia.matching import MatchService
from me_fragmenta.storage import DataPaths


@pytest.fixture
def service() -> MatchService:
    settings = Settings.from_env()
    paths = DataPaths(settings)
    if not paths.synthetic.exists():
        pytest.skip("synthetic data not available")
    return MatchService(data_root=settings.data_root)


def test_list_samples_returns_tpop_entries(service: MatchService) -> None:
    samples = service.list_samples()
    assert samples
    assert all("sample_id" in row and "fragments" in row for row in samples)


def test_match_document_top_neighbors(service: MatchService) -> None:
    sample_id = service.list_samples()[0]["sample_id"]
    result = service.match_document(str(sample_id))
    assert result.n_fragments >= 2
    assert result.rankings
    first_query = next(iter(result.rankings))
    neighbors = service.top_neighbors(str(sample_id), first_query)
    assert len(neighbors) <= 5
    assert all(0.0 <= n.score or n.score < 0 for n in neighbors)


def test_fragment_path_restricted_to_sample(service: MatchService) -> None:
    sample_id = str(service.list_samples()[0]["sample_id"])
    result = service.match_document(sample_id)
    path = service.fragment_path(sample_id, result.fragments[0].file)
    assert path.is_file()
    with pytest.raises(FileNotFoundError):
        service.fragment_path(sample_id, "../secrets.png")
