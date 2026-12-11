from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import _core
from .index import CandidateStats, DESCRIPTOR_DIM, SideAwareIndex


@dataclass(frozen=True)
class Match:
    query: int
    candidate: int
    score: float


@dataclass(frozen=True)
class MatchRun:
    rankings: dict[int, list[Match]]
    pair_scores: dict[tuple[int, int], float]
    candidates: CandidateStats
    elapsed_s: float
    coarse_pairs: frozenset[tuple[int, int]] = frozenset()
    gated_pairs: frozenset[tuple[int, int]] = frozenset()


def load_rgba(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
    elif image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    return np.ascontiguousarray(image, dtype=np.uint8)


def fragment_descriptor(image: np.ndarray) -> np.ndarray:
    return np.asarray(_core.fragment_descriptor(image), dtype=np.float64)


def border_profiles(image: np.ndarray) -> tuple[float, ...]:
    return _core.border_profiles(image)


def depth_profiles(image: np.ndarray) -> tuple[float, ...]:
    return _core.depth_profiles(image)


def _mutual_top_k_boost(
    pair_scores: dict[tuple[int, int], float],
    *,
    n_fragments: int,
    k: int,
    boost: float = 0.12,
    iterations: int = 1,
) -> dict[tuple[int, int], float]:
    """Boost scores when both fragments rank each other in top-k."""
    scores = dict(pair_scores)
    for _ in range(iterations):
        top_k: dict[int, set[int]] = {q: set() for q in range(n_fragments)}
        per_query: dict[int, list[tuple[int, float]]] = {q: [] for q in range(n_fragments)}
        for (a, b), score in scores.items():
            per_query[a].append((b, score))
            per_query[b].append((a, score))
        for query, items in per_query.items():
            ranked = sorted(items, key=lambda item: item[1], reverse=True)[:k]
            top_k[query] = {candidate for candidate, _ in ranked}

        boosted: dict[tuple[int, int], float] = {}
        for (a, b), score in scores.items():
            if b in top_k.get(a, set()) and a in top_k.get(b, set()):
                boosted[(a, b)] = score * (1.0 + boost)
            else:
                boosted[(a, b)] = score
        scores = boosted
    return scores


def _graph_consistency_boost(
    pair_scores: dict[tuple[int, int], float],
    *,
    n_fragments: int,
    top_m: int = 5,
    alpha: float = 0.18,
    iterations: int = 2,
) -> dict[tuple[int, int], float]:
    """Propagate confidence along high-scoring neighbor chains."""
    scores = dict(pair_scores)
    for _ in range(iterations):
        per_query: dict[int, list[tuple[int, float]]] = {q: [] for q in range(n_fragments)}
        for (a, b), score in scores.items():
            if score <= 0:
                continue
            per_query[a].append((b, score))
            per_query[b].append((a, score))
        neighbors = {
            q: sorted(items, key=lambda item: item[1], reverse=True)[:top_m]
            for q, items in per_query.items()
        }
        for a in range(n_fragments):
            for b, score_ab in neighbors.get(a, []):
                for c, score_bc in neighbors.get(b, []):
                    if c == a:
                        continue
                    edge = (min(a, c), max(a, c))
                    if edge not in scores:
                        continue
                    scores[edge] += min(score_ab, score_bc) * alpha
    return scores


def _profile_ranking_fusion(
    pair_scores: dict[tuple[int, int], float],
    profile_scores: dict[tuple[int, int], float],
    *,
    weight: float = 0.28,
) -> dict[tuple[int, int], float]:
    fused: dict[tuple[int, int], float] = {}
    fine_weight = 1.0 - weight
    for edge, fine in pair_scores.items():
        profile_n = max(0.0, profile_scores.get(edge, 0.0))
        fine_n = max(0.0, fine)
        fused[edge] = fine_weight * fine_n + weight * profile_n
    return fused


def _reciprocal_rank_fusion(
    components: list[dict[tuple[int, int], float]],
    edges: list[tuple[int, int]],
    *,
    n_fragments: int,
    k_const: int = 60,
    weights: list[float] | None = None,
) -> dict[tuple[int, int], float]:
    """Rank-fuse independent signals per query.

    Reciprocal Rank Fusion is scale-free: it depends only on each candidate's
    rank within a query for every signal, so weak signals cannot dominate a
    strong one through raw magnitude. Each edge accumulates the reciprocal rank
    contribution from both of its endpoints. Optional per-component ``weights``
    let a signal with known higher precision (e.g. fracture-depth geometry)
    contribute proportionally more without becoming magnitude-sensitive.
    """
    if weights is None:
        weights = [1.0] * len(components)
    per_query_rank: dict[int, dict[int, float]] = {q: {} for q in range(n_fragments)}
    for scores, weight in zip(components, weights, strict=True):
        per_query: dict[int, list[tuple[int, float]]] = {q: [] for q in range(n_fragments)}
        for (a, b), score in scores.items():
            per_query[a].append((b, score))
            per_query[b].append((a, score))
        for query, items in per_query.items():
            ranked = sorted(items, key=lambda item: item[1], reverse=True)
            for rank, (candidate, _) in enumerate(ranked):
                contrib = weight / (k_const + rank + 1)
                per_query_rank[query][candidate] = (
                    per_query_rank[query].get(candidate, 0.0) + contrib
                )
    fused: dict[tuple[int, int], float] = {}
    for a, b in edges:
        fused[(a, b)] = per_query_rank[a].get(b, 0.0) + per_query_rank[b].get(a, 0.0)
    return fused


def _profile_pair_scores(
    profiles: list[tuple[float, ...]],
    edges: list[tuple[int, int]],
) -> dict[tuple[int, int], float]:
    return {
        edge: float(_core.profile_complementary_score(profiles[edge[0]], profiles[edge[1]]))
        for edge in edges
    }


def _geometric_pair_scores(
    depths: list[tuple[float, ...]],
    edges: list[tuple[int, int]],
) -> dict[tuple[int, int], float]:
    return {
        edge: float(_core.geometric_complementary_score(depths[edge[0]], depths[edge[1]]))
        for edge in edges
    }


def _geometric_union(
    depths: list[tuple[float, ...]],
    *,
    n_fragments: int,
    per_fragment_k: int,
) -> set[tuple[int, int]]:
    """Top-k fracture-depth complementary pairs per fragment.

    The depth signal ranks true joins markedly higher than the side/profile
    descriptors, so seeding the candidate pool with its best pairs lifts coarse
    recall on large documents that the LSH probe alone misses.
    """
    if per_fragment_k <= 0:
        return set()
    pairs: set[tuple[int, int]] = set()
    for query in range(n_fragments):
        scored = [
            (
                cand,
                float(_core.geometric_complementary_score(depths[query], depths[cand])),
            )
            for cand in range(n_fragments)
            if cand != query
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        for cand, _ in scored[:per_fragment_k]:
            pairs.add((min(query, cand), max(query, cand)))
    return pairs


def _refine_profile_rescue(
    images: list[np.ndarray],
    profiles: list[tuple[float, ...]],
    pair_scores: dict[tuple[int, int], float],
    profile_scores: dict[tuple[int, int], float],
    *,
    n_fragments: int,
    retain_k: int,
    refine_dim: int = 128,
    refine_window: int = 12,
    profile_pool_k: int = 8,
) -> dict[tuple[int, int], float]:
    """Re-score pairs that profile ranks highly but the fast fine pass under-ranked."""
    per_query_fine: dict[int, list[tuple[int, float]]] = {q: [] for q in range(n_fragments)}
    per_query_profile: dict[int, list[tuple[int, float]]] = {q: [] for q in range(n_fragments)}
    for (a, b), score in pair_scores.items():
        per_query_fine[a].append((b, score))
        per_query_fine[b].append((a, score))
        profile = profile_scores[(a, b)]
        per_query_profile[a].append((b, profile))
        per_query_profile[b].append((a, profile))

    rescue: dict[tuple[int, int], float] = {}
    for query in range(n_fragments):
        fine_top = {
            cand
            for cand, _ in sorted(
                per_query_fine[query], key=lambda item: item[1], reverse=True
            )[:retain_k]
        }
        profile_ranked = sorted(
            per_query_profile[query], key=lambda item: item[1], reverse=True
        )[:profile_pool_k]
        for candidate, profile_score in profile_ranked:
            if candidate in fine_top or profile_score < 0.05:
                continue
            edge = (min(query, candidate), max(query, candidate))
            if edge in pair_scores:
                rescue[edge] = profile_score

    if not rescue:
        return pair_scores
    if len(rescue) > n_fragments * 10:
        rescue = dict(
            sorted(rescue.items(), key=lambda item: item[1], reverse=True)[
                : n_fragments * 10
            ]
        )

    rescue_list = np.asarray(sorted(rescue), dtype=np.int32)
    refined_scores = _core.pair_match_scores_batch(
        images=images,
        profiles=profiles,
        pairs=rescue_list,
        max_dim=refine_dim,
        window=refine_window,
        refined=True,
    )
    output = dict(pair_scores)
    for (a, b), refined in zip(rescue_list, refined_scores, strict=True):
        edge = (int(a), int(b))
        output[edge] = max(output[edge], float(refined))
    return output


class FragmentMatcher:
    """
    Coarse-to-fine fragment matcher.

    Small documents (N <= exhaustive_max_fragments) score every pair with the
    high-res fine kernel and a light profile blend; gating and structural boosts
    are skipped because they only add noise on a tiny, distractor-free pool.

    Large documents use complementary side LSH + profile union to build a
    candidate pool, score it with the fracture-profile / cross-seam / guided-seam
    fine kernel, then rank-fuse fine, profile, and coarse signals with Reciprocal
    Rank Fusion before graph-consistency and mutual-NN boosting. Geometric fracture
    depth is folded into the fine kernel itself.
    """

    def __init__(
        self,
        *,
        candidates_per_fragment: int = 5,
        lsh_planes: int = 8,
        max_fine_dimension: int = 96,
        refine_dimension: int = 128,
        seam_window: int = 8,
        refine_window: int = 12,
        seed: int = 42,
        mutual_nn_boost: bool = True,
        graph_boost: bool = True,
        two_pass_refine: bool = False,
        exhaustive_max_fragments: int = 32,
        large_doc_fragment_threshold: int = 20,
        structural_min_fragments: int = 25,
        fuse_coarse_signal: bool = True,
        geometric_fusion_weight: float = 5.0,
        geometric_union_k: int = 4,
    ) -> None:
        self.candidates_per_fragment = candidates_per_fragment
        self.lsh_planes = lsh_planes
        self.max_fine_dimension = max_fine_dimension
        self.refine_dimension = refine_dimension
        self.seam_window = seam_window
        self.refine_window = refine_window
        self.seed = seed
        self.mutual_nn_boost = mutual_nn_boost
        self.graph_boost = graph_boost
        self.two_pass_refine = two_pass_refine
        # Small documents: score every pair with the higher-res fine kernel; the
        # coarse stage otherwise discards true joins and there is no speed concern.
        self.exhaustive_max_fragments = exhaustive_max_fragments
        self.large_doc_fragment_threshold = large_doc_fragment_threshold
        # Structural fusion (RRF + graph/mutual-NN) is worthwhile once a document
        # has enough fragments to form informative neighbor chains, even when the
        # pool is scored exhaustively. Below this it only adds noise.
        self.structural_min_fragments = structural_min_fragments
        # The coarse complementary score is the signal used to retrieve the pool;
        # folding it back into the fusion can pull rankings toward that weak order.
        self.fuse_coarse_signal = fuse_coarse_signal
        # Fracture-depth geometry is the most discriminative single signal for true
        # joins; weight it heavily in fusion and seed the large-doc pool with its
        # top pairs. 0 disables (e.g. to fall back to pre-0.6 behaviour).
        self.geometric_fusion_weight = geometric_fusion_weight
        self.geometric_union_k = geometric_union_k
        self.max_area_ratio = 2.4
        self.max_luma_z = 2.2
        self.large_doc_max_area_ratio = 8.0
        self.large_doc_max_luma_z = 3.0

    def match(self, fragments: list[np.ndarray]) -> MatchRun:
        if len(fragments) < 2:
            raise ValueError("at least two fragments are required")
        images = [np.asarray(image, dtype=np.uint8, order="C") for image in fragments]
        started = time.perf_counter()
        n_fragments = len(images)

        descriptors = np.asarray(
            [fragment_descriptor(image) for image in images],
            dtype=np.float32,
        )
        profiles = [border_profiles(image) for image in images]
        depths = [depth_profiles(image) for image in images]
        use_geometry = self.geometric_fusion_weight > 0.0
        if descriptors.shape[1] != DESCRIPTOR_DIM:
            raise RuntimeError(f"unexpected descriptor dimension: {descriptors.shape[1]}")

        index = SideAwareIndex(n_planes=self.lsh_planes, seed=self.seed).fit(
            descriptors,
            profiles=profiles,
        )
        exhaustive = n_fragments <= self.exhaustive_max_fragments
        if exhaustive:
            candidate_pairs = {
                (a, b) for a in range(n_fragments) for b in range(a + 1, n_fragments)
            }
        else:
            candidate_pairs = index.candidate_pairs(k=self.candidates_per_fragment)
            if use_geometry and self.geometric_union_k > 0:
                candidate_pairs = candidate_pairs | _geometric_union(
                    depths,
                    n_fragments=n_fragments,
                    per_fragment_k=self.geometric_union_k,
                )
        alpha_masks = [(img[:, :, 3] > 0) for img in images]
        areas = np.asarray([mask.sum() for mask in alpha_masks], dtype=np.float32)
        means = []
        for img, mask in zip(images, alpha_masks, strict=True):
            if mask.sum() == 0:
                means.append(0.0)
                continue
            bgr = img[:, :, :3].astype(np.float32)
            lum = 0.114 * bgr[:, :, 0] + 0.587 * bgr[:, :, 1] + 0.299 * bgr[:, :, 2]
            means.append(float(lum[mask].mean()))
        means_arr = np.asarray(means, dtype=np.float32)
        mu = float(means_arr.mean())
        sigma = float(means_arr.std()) if float(means_arr.std()) > 1e-6 else 1.0
        luma_z = (means_arr - mu) / sigma

        if exhaustive:
            # Keep every pair: fine scoring is cheap at this size and gating hurts recall.
            gated_pairs = sorted(candidate_pairs)
        else:
            if n_fragments >= self.large_doc_fragment_threshold:
                max_area_ratio = self.large_doc_max_area_ratio
                max_luma_z = self.large_doc_max_luma_z
            else:
                max_area_ratio = self.max_area_ratio
                max_luma_z = self.max_luma_z

            gated_pairs = []
            for a, b in sorted(candidate_pairs):
                aa = areas[a]
                bb = areas[b]
                ratio = float(max(aa, bb) / max(1.0, min(aa, bb)))
                if ratio > max_area_ratio:
                    continue
                if abs(float(luma_z[a] - luma_z[b])) > max_luma_z:
                    continue
                gated_pairs.append((a, b))
        pair_list = np.asarray(gated_pairs, dtype=np.int32)

        if len(pair_list) == 0:
            scores: list[float] = []
        else:
            scores = _core.pair_match_scores_batch(
                images=images,
                profiles=profiles,
                pairs=pair_list,
                max_dim=self.refine_dimension if exhaustive else self.max_fine_dimension,
                window=self.refine_window if exhaustive else self.seam_window,
                refined=exhaustive,
            )

        pair_scores: dict[tuple[int, int], float] = {}
        for (a, b), score in zip(pair_list, scores, strict=True):
            pair_scores[(int(a), int(b))] = float(score)

        profile_scores = _profile_pair_scores(profiles, gated_pairs)

        if (
            self.two_pass_refine
            and pair_scores
            and not exhaustive
            and n_fragments >= self.large_doc_fragment_threshold
        ):
            pair_scores = _refine_profile_rescue(
                images,
                profiles,
                pair_scores,
                profile_scores,
                n_fragments=n_fragments,
                retain_k=self.candidates_per_fragment,
                refine_dim=self.refine_dimension,
                refine_window=self.refine_window,
            )

        structural_boosts = n_fragments >= self.structural_min_fragments
        if exhaustive:
            # Small clean pools keep the high-res fine kernel's magnitude via a light
            # profile blend (RRF would discard it and hurt them). Medium docs instead
            # rank-fuse the strong fracture-depth geometry in: their true joins are
            # already pooled but the fine pass under-ranks them.
            if pair_scores:
                if structural_boosts and use_geometry:
                    geometric_scores = _geometric_pair_scores(depths, list(pair_scores))
                    pair_scores = _reciprocal_rank_fusion(
                        [pair_scores, profile_scores, geometric_scores],
                        list(pair_scores),
                        n_fragments=n_fragments,
                        weights=[1.0, 1.0, self.geometric_fusion_weight],
                    )
                else:
                    pair_scores = _profile_ranking_fusion(pair_scores, profile_scores)
        else:
            # Large pools: rank-fuse fine/profile/coarse signals. RRF avoids weight
            # tuning and resists false positives when magnitudes are unreliable.
            if pair_scores:
                components = [pair_scores, profile_scores]
                weights = [1.0, 1.0]
                if self.fuse_coarse_signal:
                    coarse_scores = {
                        edge: max(0.0, index.complementary_score(*edge))
                        for edge in pair_scores
                    }
                    components.append(coarse_scores)
                    weights.append(1.0)
                if use_geometry:
                    geometric_scores = _geometric_pair_scores(depths, list(pair_scores))
                    components.append(geometric_scores)
                    weights.append(self.geometric_fusion_weight)
                pair_scores = _reciprocal_rank_fusion(
                    components,
                    list(pair_scores),
                    n_fragments=n_fragments,
                    weights=weights,
                )

        if structural_boosts and pair_scores:
            if self.graph_boost:
                pair_scores = _graph_consistency_boost(
                    pair_scores,
                    n_fragments=n_fragments,
                    alpha=0.20,
                )
            if self.mutual_nn_boost:
                pair_scores = _mutual_top_k_boost(
                    pair_scores,
                    n_fragments=n_fragments,
                    k=self.candidates_per_fragment,
                    boost=0.10,
                    iterations=2,
                )

        rankings: dict[int, list[Match]] = {}
        for query in range(len(images)):
            matches: list[Match] = []
            for candidate in range(len(images)):
                if candidate == query:
                    continue
                edge = (min(query, candidate), max(query, candidate))
                if edge not in pair_scores:
                    continue
                matches.append(
                    Match(
                        query=query,
                        candidate=candidate,
                        score=pair_scores[edge],
                    )
                )
            rankings[query] = sorted(matches, key=lambda item: item.score, reverse=True)

        possible_pairs = len(images) * (len(images) - 1) // 2
        return MatchRun(
            rankings=rankings,
            pair_scores=pair_scores,
            candidates=CandidateStats(
                fragments=len(images),
                possible_pairs=possible_pairs,
                candidate_pairs=len(gated_pairs),
            ),
            elapsed_s=time.perf_counter() - started,
            coarse_pairs=frozenset(candidate_pairs),
            gated_pairs=frozenset(gated_pairs),
        )

    def match_paths(self, paths: list[str | Path]) -> MatchRun:
        return self.match([load_rgba(path) for path in paths])
