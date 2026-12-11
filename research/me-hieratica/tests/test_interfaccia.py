from __future__ import annotations

from pathlib import Path

from hieratica.interfaccia.matching import MatchService, _grid_to_png
import numpy as np


def test_grid_to_png_header():
    grid = np.zeros((20, 20), dtype=np.uint8)
    grid[5:15, 5:15] = 255
    png = _grid_to_png(grid, scale=2)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png) > 50


def test_match_service_smoke(tmp_path: Path | None = None):
    root = Path(__file__).resolve().parents[1] / "data"
    if not (root / "tabin-stats" / "datasetstats.csv").exists():
        return
    service = MatchService(data_root=root, top_k=5)
    assert service.dataset.size > 100
    assert len(service.list_codes()) > 10
    signs = service.list_signs(service.list_codes()[0]["sign_code"])  # type: ignore[index]
    assert signs
    result = service.match(int(signs[0]["index"]), quality="fast", top_k=5)
    payload = service.result_to_dict(result)
    assert payload["query_index"] == signs[0]["index"]
    assert len(payload["candidates"]) == 5
    assert service.render_png(int(signs[0]["index"])).startswith(b"\x89PNG")
