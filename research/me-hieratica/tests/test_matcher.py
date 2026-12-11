import numpy as np
import pytest

from hieratica.benchmark import evaluate_leave_one_out
from hieratica.data import SignRecord, TabinDataset, _pixels_to_binary_grids, _precompute_fft_banks
from hieratica.matcher import MatchConfig, MatcherMode, match_sign


def _toy_dataset() -> TabinDataset:
    base = np.array([0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0], dtype=np.float32)
    pixels16 = np.stack([np.pad(base, (0, 256 - base.size)) for _ in range(6)])
    pixels20 = np.stack([np.pad(base, (0, 400 - base.size)) for _ in range(6)])
    pixels25 = np.stack([np.pad(base, (0, 625 - base.size)) for _ in range(6)])
    aspect_ratios = np.ones(6, dtype=np.float32)
    aspect_order = np.argsort(aspect_ratios, kind="mergesort")
    records = [
        SignRecord(0, "A1_0001_1_1_1.png", "A1", 1.0, 1, 1, 1),
        SignRecord(1, "A1_0002_1_1_1.png", "A1", 1.0, 1, 1, 1),
        SignRecord(2, "G1_0003_1_1_1.png", "G1", 1.0, 1, 1, 1),
        SignRecord(3, "G1_0004_1_1_1.png", "G1", 1.0, 1, 1, 1),
        SignRecord(4, "D21_0005_1_1_2.png", "D21", 1.0, 2, 1, 1),
        SignRecord(5, "X1_0006_1_1_2.png", "X1", 1.0, 2, 1, 1),
    ]
    fft_real, fft_imag = _precompute_fft_banks(pixels20, 20)
    binary_grids = {
        16: _pixels_to_binary_grids(pixels16, 16),
        20: _pixels_to_binary_grids(pixels20, 20),
        25: _pixels_to_binary_grids(pixels25, 25),
    }
    return TabinDataset(
        records=records,
        pixels={16: pixels16, 20: pixels20, 25: pixels25},
        sign_codes=np.array([r.sign_code for r in records]),
        aspect_ratios=aspect_ratios,
        text_ids=np.array([r.text_id for r in records], dtype=np.int32),
        binary_grids_20=binary_grids[20],
        fft_real_20=fft_real,
        fft_imag_20=fft_imag,
        aspect_sorted_indices=aspect_order.astype(np.int32),
        aspect_sorted_ratios=aspect_ratios[aspect_order],
        binary_grids=binary_grids,
    )


def test_plus_matches_identical_class() -> None:
    dataset = _toy_dataset()
    result = match_sign(dataset, query_index=0, mode=MatcherMode.PLUS)
    assert result.predicted_sign_code == "A1"


def test_plus_v4_multiscale_matches_identical_class() -> None:
    dataset = _toy_dataset()
    result = match_sign(dataset, query_index=0, mode=MatcherMode.PLUS_V4)
    assert result.predicted_sign_code == "A1"


def test_plus_v4_resolves_multiscale_idm() -> None:
    from hieratica.matcher import _resolve_fft

    resolved = _resolve_fft(MatcherMode.PLUS_V4, MatchConfig())
    assert tuple(resolved.idm_scales) == (16, 20, 25)


def test_multiscale_idm_pseudo_scores_ranks_true_class_first() -> None:
    from hieratica.idm import multiscale_idm_pseudo_scores

    dataset = _toy_dataset()
    candidates = np.array([1, 2, 3, 4, 5], dtype=np.int64)
    scores = multiscale_idm_pseudo_scores(
        dataset, 0, candidates, (16, 20, 25)
    )
    # index 1 is the other A1 instance (identical to query 0) -> best (lowest) score
    assert candidates[int(np.argmin(scores))] == 1
    assert scores.shape[0] == candidates.size


def test_multiscale_single_scale_equals_grid20() -> None:
    from hieratica.idm import (
        idm_scores_grids,
        multiscale_idm_pseudo_scores,
    )

    dataset = _toy_dataset()
    candidates = np.array([1, 2, 3, 4, 5], dtype=np.int64)
    fused = multiscale_idm_pseudo_scores(dataset, 0, candidates, (20,))
    raw = idm_scores_grids(
        dataset.binary_grids_20[0], dataset.binary_grids_20[candidates]
    )
    assert np.allclose(fused, raw)


def test_benchmark_runs_on_toy_dataset() -> None:
    dataset = _toy_dataset()
    metrics = evaluate_leave_one_out(
        dataset,
        mode=MatcherMode.PLUS,
        sample_size=None,
        seed=1,
        config=MatchConfig(idm_retrieval_depth=0),
    )
    assert metrics.sample_size == 6
    assert metrics.prediction_top1 >= 30.0
