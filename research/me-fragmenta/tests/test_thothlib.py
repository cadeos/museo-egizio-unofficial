from __future__ import annotations

import numpy as np

from fragmenta import (
    DESCRIPTOR_DIM,
    EdgeLSHIndex,
    FragmentMatcher,
    SideAwareIndex,
    adaptive_candidates_per_fragment,
    border_profiles,
    fragment_descriptor,
)
from fragmenta import _core


def _fragment(width: int, height: int) -> np.ndarray:
    image = np.zeros((height + 8, width + 8, 4), dtype=np.uint8)
    image[4:-4, 4:-4, :3] = 120
    image[4:-4, 4:-4, 3] = 255
    return image


def test_native_embedding_accepts_strided_zero_copy_view() -> None:
    image = _fragment(30, 20)
    alpha_view = image[:, :, 3]
    assert not alpha_view.flags.c_contiguous
    embedding = _core.edge_embedding(alpha_view)
    assert len(embedding) == 24
    assert all(np.isfinite(embedding))


def test_fragment_descriptor_shape() -> None:
    descriptor = fragment_descriptor(_fragment(40, 30))
    assert descriptor.shape == (DESCRIPTOR_DIM,)
    assert np.isfinite(descriptor).all()


def test_native_seam_score_is_finite() -> None:
    score = _core.seam_score(_fragment(30, 20), _fragment(20, 30), 64)
    assert np.isfinite(score)


def test_border_profiles_shape() -> None:
    profiles = border_profiles(_fragment(40, 30))
    assert len(profiles) == 128


def test_profile_complementary_score_finite() -> None:
    left = border_profiles(_fragment(30, 20))
    right = border_profiles(_fragment(20, 30))
    score = _core.profile_complementary_score(left, right)
    assert np.isfinite(score)


def test_depth_profiles_and_geometric_score_finite() -> None:
    from fragmenta.matcher import depth_profiles

    left = depth_profiles(_fragment(30, 20))
    right = depth_profiles(_fragment(20, 30))
    assert len(left) == 128
    score = _core.geometric_complementary_score(left, right)
    assert np.isfinite(score)
    assert score >= 0.0


def test_pair_match_scores_batch() -> None:
    images = [_fragment(24, 18), _fragment(20, 26), _fragment(28, 22)]
    profiles = [border_profiles(image) for image in images]
    pairs = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
    batch = _core.pair_match_scores_batch(
        images=images,
        profiles=profiles,
        pairs=pairs,
        max_dim=64,
        window=8,
    )
    assert len(batch) == 3
    assert all(np.isfinite(score) for score in batch)


def test_adaptive_candidates_scales_with_document_size() -> None:
    assert adaptive_candidates_per_fragment(8, 5) == 5
    assert adaptive_candidates_per_fragment(19, 5) == 5
    assert adaptive_candidates_per_fragment(44, 5) >= 7
    assert adaptive_candidates_per_fragment(79, 5) >= 8


def test_lsh_candidate_pairs_reduce_fine_work() -> None:
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(20, 24)).astype(np.float32)
    pairs = EdgeLSHIndex(seed=0).fit(vectors).candidate_pairs(k=3)
    assert 0 < len(pairs) < 20 * 19 // 2


def test_side_aware_index_uses_complementary_pairs() -> None:
    rng = np.random.default_rng(1)
    descriptors = rng.normal(size=(10, DESCRIPTOR_DIM)).astype(np.float32)
    pairs = SideAwareIndex(seed=1).fit(descriptors).candidate_pairs(k=2)
    assert pairs
    assert all(0 <= a < b < 10 for a, b in pairs)


def test_matcher_scores_only_candidate_pairs() -> None:
    fragments = [_fragment(20 + i, 30 + (i % 2) * 5) for i in range(8)]
    result = FragmentMatcher(
        candidates_per_fragment=2,
        max_fine_dimension=64,
        exhaustive_max_fragments=0,
    ).match(fragments)
    assert result.candidates.candidate_pairs < result.candidates.possible_pairs
    assert set(result.rankings) == set(range(8))


def test_matcher_exhaustive_small_documents() -> None:
    fragments = [_fragment(20 + i, 30 + (i % 2) * 5) for i in range(6)]
    result = FragmentMatcher(
        max_fine_dimension=64,
        refine_dimension=64,
        exhaustive_max_fragments=26,
    ).match(fragments)
    assert result.candidates.candidate_pairs == result.candidates.possible_pairs
    assert set(result.rankings) == set(range(6))


def test_structural_boosts_apply_to_medium_exhaustive_docs() -> None:
    # Documents at or above structural_min_fragments get graph/mutual-NN boosts
    # even when scored exhaustively; below it they keep the plain profile blend.
    fragments = [_fragment(20 + i, 30 + (i % 3) * 4) for i in range(12)]

    boosted = FragmentMatcher(
        candidates_per_fragment=3,
        max_fine_dimension=64,
        refine_dimension=64,
        exhaustive_max_fragments=32,
        structural_min_fragments=8,
    ).match(fragments)
    plain = FragmentMatcher(
        candidates_per_fragment=3,
        max_fine_dimension=64,
        refine_dimension=64,
        exhaustive_max_fragments=32,
        structural_min_fragments=99,
    ).match(fragments)

    # Same candidate pool (exhaustive), but the boost path changes the fusion.
    assert boosted.candidates.candidate_pairs == plain.candidates.candidate_pairs
    assert boosted.pair_scores != plain.pair_scores


def test_geometric_signal_changes_large_doc_ranking() -> None:
    fragments = [_fragment(20 + (i * 3) % 30, 24 + (i * 5) % 20) for i in range(40)]
    with_geom = FragmentMatcher(
        candidates_per_fragment=3,
        max_fine_dimension=64,
        exhaustive_max_fragments=0,
        geometric_fusion_weight=5.0,
    ).match(fragments)
    without_geom = FragmentMatcher(
        candidates_per_fragment=3,
        max_fine_dimension=64,
        exhaustive_max_fragments=0,
        geometric_fusion_weight=0.0,
        geometric_union_k=0,
    ).match(fragments)
    assert with_geom.pair_scores != without_geom.pair_scores
    # geometric union can only enlarge the candidate pool, never shrink it
    assert with_geom.candidates.candidate_pairs >= without_geom.candidates.candidate_pairs


def test_geometric_union_adds_pairs() -> None:
    from fragmenta.matcher import _geometric_union, depth_profiles

    fragments = [_fragment(20 + (i * 7) % 40, 24 + (i * 11) % 24) for i in range(30)]
    depths = [depth_profiles(f) for f in fragments]
    union = _geometric_union(depths, n_fragments=len(fragments), per_fragment_k=4)
    assert union
    assert all(0 <= a < b < len(fragments) for a, b in union)


def test_weighted_rrf_favors_heavier_component() -> None:
    from fragmenta.matcher import _reciprocal_rank_fusion

    # signal_a prefers edge (0,1); signal_b prefers edge (0,2). Heavier weight wins.
    signal_a = {(0, 1): 1.0, (0, 2): 0.0}
    signal_b = {(0, 1): 0.0, (0, 2): 1.0}
    edges = [(0, 1), (0, 2)]
    fused = _reciprocal_rank_fusion(
        [signal_a, signal_b], edges, n_fragments=3, weights=[1.0, 5.0]
    )
    assert fused[(0, 2)] > fused[(0, 1)]


def test_fuse_coarse_signal_toggle_changes_large_doc_scores() -> None:
    fragments = [_fragment(20 + (i * 3) % 30, 24 + (i * 5) % 20) for i in range(40)]
    with_coarse = FragmentMatcher(
        candidates_per_fragment=3,
        max_fine_dimension=64,
        exhaustive_max_fragments=0,
        fuse_coarse_signal=True,
    ).match(fragments)
    without_coarse = FragmentMatcher(
        candidates_per_fragment=3,
        max_fine_dimension=64,
        exhaustive_max_fragments=0,
        fuse_coarse_signal=False,
    ).match(fragments)
    assert with_coarse.pair_scores != without_coarse.pair_scores
