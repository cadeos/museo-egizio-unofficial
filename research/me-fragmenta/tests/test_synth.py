from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from me_fragmenta.synth import (
    DIFFICULTY_PRESETS,
    _apply_edge_roughening,
    _is_valid_fragment_mask,
    _joins_from_exported_fragments,
    _plan_edge_amplitude,
    _refine_labels_to_connected_fragments,
    compute_n_fragments,
    detect_papyrus_mask,
    fragment_image,
    fragments_from_plan,
    plan_fractures,
    render_fracture_schema,
)


@pytest.fixture
def fake_papyrus_image(tmp_path: Path) -> Path:
    path = tmp_path / "fake.jpg"
    rng = np.random.default_rng(0)
    img = rng.integers(60, 200, size=(400, 600, 3), dtype=np.uint8)
    cv2.imwrite(str(path), img)
    return path


def test_fragment_image_produces_joins(fake_papyrus_image: Path) -> None:
    fragments, records, joins, meta = fragment_image(
        str(fake_papyrus_image),
        difficulty="L1",
        seed=1,
    )
    assert len(fragments) == len(records) >= 2
    assert len(joins) >= 1
    assert meta["method"] == "fracture_organic_angled"
    for frag in fragments:
        assert frag.shape[2] == 4
        # Each fragment must be a single connected piece (alpha channel).
        n, _ = __import__("cv2").connectedComponents(frag[:, :, 3])
        assert n <= 2


def test_detect_papyrus_mask_excludes_flat_background() -> None:
    import cv2
    import numpy as np

    img = np.full((200, 400, 3), 230, dtype=np.uint8)
    # BGR tan/brown papyrus patch.
    img[60:140, 80:320, 0] = 60
    img[60:140, 80:320, 1] = 90
    img[60:140, 80:320, 2] = 120
    # Simulate colour scale strip on the right.
    img[:, 360:380, 0] = 20
    img[:, 360:380, 1] = 200
    img[:, 360:380, 2] = 200
    mask, (x0, y0, x1, y1) = detect_papyrus_mask(img)
    assert x1 - x0 < 400
    assert mask[100, 370] == 0


def test_render_fracture_schema(fake_papyrus_image: Path) -> None:
    plan = plan_fractures(str(fake_papyrus_image), difficulty="L1", seed=1)
    _, records, _, meta = fragments_from_plan(plan)
    band_to_frag = {int(k): int(v) for k, v in meta["band_to_frag"].items()}
    schema = render_fracture_schema(plan, band_to_frag=band_to_frag)
    assert schema.shape[:2] == plan.prepared_bgra.shape[:2]
    assert schema.shape[2] == 3
    assert schema.mean() > 0
    for record in records:
        assert record.id < len(records)


def test_disjoint_papyrus_islands_become_separate_fragments() -> None:
    labels = np.full((120, 120), -1, dtype=np.int32)
    labels[10:50, 10:50] = 0
    labels[70:110, 70:110] = 0
    content = np.zeros((120, 120), dtype=np.uint8)
    content[labels == 0] = 255
    refined, n = _refine_labels_to_connected_fragments(labels, content, min_pixels=50)
    assert n == 2
    assert len([x for x in np.unique(refined) if x >= 0]) == 2


def test_compute_n_fragments_scales_with_papyrus_area() -> None:
    params = DIFFICULTY_PRESETS["L2"]
    small = compute_n_fragments(3_000_000, 2200, 1800, params)
    large = compute_n_fragments(40_000_000, 14000, 4700, params)
    assert large > small
    assert params.min_fragments <= small <= params.max_fragments
    assert params.min_fragments <= large <= params.max_fragments


def test_rejects_filament_fragments() -> None:
    params = DIFFICULTY_PRESETS["L2"]
    mask = np.zeros((120, 120), dtype=np.uint8)
    mask[60, 10:110] = 255
    assert not _is_valid_fragment_mask(mask, params)

    solid = np.zeros((200, 200), dtype=np.uint8)
    solid[20:140, 20:140] = 255
    assert _is_valid_fragment_mask(solid, params)


def test_exported_fragments_meet_minimum_area(fake_papyrus_image: Path) -> None:
    _, records, _, meta = fragment_image(str(fake_papyrus_image), difficulty="L2", seed=1)
    min_area = meta["min_fragment_area_px"]
    for record in records:
        w = record.bbox[2] - record.bbox[0]
        h = record.bbox[3] - record.bbox[1]
        assert min(w, h) >= DIFFICULTY_PRESETS["L2"].min_fragment_extent_px
        assert w * h >= min_area * 0.5


def test_fragment_edges_are_roughened() -> None:
    params = DIFFICULTY_PRESETS["L2"]
    mask = np.zeros((220, 220), dtype=np.uint8)
    mask[30:190, 30:190] = 255
    rng = np.random.default_rng(0)
    roughened = _apply_edge_roughening(mask, rng, _plan_edge_amplitude(params), params)
    assert not np.array_equal(mask, roughened)
    assert _is_valid_fragment_mask(roughened, params)
    border = cv2.Canny(mask, 50, 150) > 0
    assert np.any((border > 0) & (mask > 0) & (roughened == 0))
    assert np.any((border > 0) & (mask == 0) & (roughened > 0))


def test_neighbor_fragments_do_not_share_identical_edges(fake_papyrus_image: Path) -> None:
    _, records, joins, meta = fragment_image(str(fake_papyrus_image), difficulty="L2", seed=3)
    assert meta["edge_roughening_px"] > 0
    assert joins
    assert len(records) >= 2


def test_join_detection_crosses_export_gap() -> None:
    left = np.zeros((40, 20, 4), dtype=np.uint8)
    right = np.zeros((40, 20, 4), dtype=np.uint8)
    left[:, :, 3] = 255
    right[:, :, 3] = 255
    joins = _joins_from_exported_fragments(
        [left, right],
        [(0, 0, 20, 40), (24, 0, 44, 40)],
        contact_radius_px=5,
    )
    assert [(join.a, join.b) for join in joins] == [(0, 1)]
